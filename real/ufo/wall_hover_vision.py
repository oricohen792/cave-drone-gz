"""Wall-hover vision: valid tracking only, bounded fallback, absolute vs relative pose.

Monocular (x,y,s) is image motion, not physical state. Scale may latch onto distant scenery.
Never invents ok measurements. Origin lock requires enough features.
"""
from __future__ import annotations

import importlib.util
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np


class TrackingState(str, Enum):
    WAITING_FOR_REFERENCE = "WAITING_FOR_REFERENCE"
    TRACKING = "TRACKING"
    DEGRADED = "DEGRADED"
    LOST = "LOST"
    RELOCALIZING = "RELOCALIZING"


class PoseMode(str, Enum):
    ABSOLUTE = "ABSOLUTE"  # vs original reference chain
    RELATIVE = "RELATIVE"  # vs recent frame only; not for absolute PD
    UNKNOWN = "UNKNOWN"


# Timing / quality knobs (do not weaken by raising stale threshold elsewhere).
MIN_ORIGIN_FEATURES = 15
MATCH_BUDGET_MS = 80.0
HISTORY_FALLBACK_MAX = 3
HISTORY_ALLOW_WIDE = False


@dataclass
class SimilarityPose:
    """Similarity in image coords: p' = s * R(theta) * p + t. Identity = (1,0,0,0)."""

    tx: float = 0.0
    ty: float = 0.0
    scale: float = 1.0
    theta: float = 0.0  # radians, image plane

    def compose(self, other: "SimilarityPose") -> "SimilarityPose":
        # Apply self then other: p2 = other(self(p))
        c, s = np.cos(self.theta), np.sin(self.theta)
        R = np.array([[c, -s], [s, c]]) * self.scale
        t1 = np.array([self.tx, self.ty])
        t2 = np.array([other.tx, other.ty])
        c2, s2 = np.cos(other.theta), np.sin(other.theta)
        R2 = np.array([[c2, -s2], [s2, c2]]) * other.scale
        R3 = R2 @ R
        t3 = R2 @ t1 + t2
        scale = float(np.linalg.norm(R3[:, 0]))
        theta = float(np.arctan2(R3[1, 0], R3[0, 0]))
        return SimilarityPose(float(t3[0]), float(t3[1]), scale, theta)

    def inverse(self) -> "SimilarityPose":
        c, s = np.cos(self.theta), np.sin(self.theta)
        R = np.array([[c, -s], [s, c]]) * self.scale
        Rinv = np.linalg.inv(R)
        t = -Rinv @ np.array([self.tx, self.ty])
        return SimilarityPose(float(t[0]), float(t[1]), 1.0 / max(1e-9, self.scale), -self.theta)

    def as_xy_s(self) -> Tuple[float, float, float]:
        return self.tx, self.ty, self.scale


@dataclass
class Measurement:
    valid: bool
    x: float = 0.0
    y: float = 0.0
    s: float = 1.0
    n: int = 0
    capture_t: float = 0.0
    process_start: float = 0.0
    process_end: float = 0.0
    frame_id: int = 0
    measurement_id: int = 0
    reference_id: int = -1
    reference_age_ms: float = 0.0
    match_method: str = "none"
    inlier_count: int = 0
    spatial_coverage: float = 0.0
    reprojection_error: float = float("nan")
    conf_x: float = 0.0
    conf_y: float = 0.0
    conf_s: float = 0.0
    conf_track: float = 0.0
    absolute_to_origin: bool = False
    pose_mode: PoseMode = PoseMode.UNKNOWN
    reason: str = ""
    tracking_state: TrackingState = TrackingState.LOST
    match_attempts: int = 0
    latency_breakdown_ms: Dict[str, float] = field(default_factory=dict)

    @property
    def processing_duration_ms(self) -> float:
        if self.process_end <= self.process_start:
            return 0.0
        return 1000.0 * (self.process_end - self.process_start)

    def age_ms(self, now: float) -> float:
        # capture_t == 0.0 is a valid virtual-clock timestamp; only NaN/inf are invalid.
        if self.capture_t != self.capture_t or abs(self.capture_t) == float("inf"):
            return float("inf")
        return 1000.0 * max(0.0, now - self.capture_t)

    def usable_for_absolute_pd(self, now: float, stale_ms: float) -> bool:
        return (
            self.valid
            and self.pose_mode == PoseMode.ABSOLUTE
            and self.absolute_to_origin
            and self.age_ms(now) <= stale_ms
            and self.conf_track >= 0.25
        )


@dataclass
class FrameRecord:
    frame_id: int
    capture_t: float
    gray: np.ndarray
    pose_from_origin: Optional[SimilarityPose] = None  # None => unknown absolute
    linked_to_origin: bool = False


@dataclass
class TrackerSnapshot:
    state: TrackingState
    measurement: Measurement
    last_valid: Optional[Measurement]
    consecutive_failures: int
    time_since_last_valid: float
    soft_rekeys: int
    hard_resets: int
    recovered_matches: int
    state_reason: str = ""
    ref_change_reason: str = ""
    origin_ok: bool = False


def _load_matcher(path: str):
    spec = importlib.util.spec_from_file_location("wall_hover_matcher_plugin", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def count_features(gray: np.ndarray) -> int:
    pts = cv2.goodFeaturesToTrack(gray, 300, 0.01, 10, blockSize=5)
    return 0 if pts is None else int(len(pts))


def match_pair(
    matcher,
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    allow_wide: bool = True,
) -> Optional[Dict[str, Any]]:
    """Cheap path: LK/homography via fit. When allow_wide=False, skip wide template search."""
    try:
        if allow_wide:
            wide, x, y, H = matcher.fit(ref_gray, cur_gray)
        else:
            # Call track+fit pieces without wide: duplicate narrow path from wall_flow_v3.fit
            pair = matcher.track(ref_gray, cur_gray, False)
            if pair is None:
                return None
            p, q = pair
            H, hm = cv2.findHomography(p, q, cv2.RANSAC, 3.0)
            if H is not None and hm.sum() >= max(12, 0.55 * len(p)):
                x, y = p[hm.ravel() > 0], q[hm.ravel() > 0]
                coverage = min(cv2.contourArea(cv2.convexHull(t)) / ref_gray.size for t in (x, y))
                corners = np.float64([[0, 0], [ref_gray.shape[1], 0], [0, ref_gray.shape[0]], ref_gray.shape[::-1]])
                den = corners @ H[2, :2] + H[2, 2]
                if coverage <= 0.12 or den.min() <= 0.25 or np.linalg.det(H) <= 0:
                    H = None
                    M, mask = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=2)
                    if M is None or mask.sum() < max(6, 0.55 * len(p)):
                        return None
                    x, y = p[mask.ravel() > 0], q[mask.ravel() > 0]
                    wide = False
                else:
                    wide = False
            else:
                M, mask = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=2)
                if M is None or mask.sum() < max(6, 0.55 * len(p)):
                    return None
                x, y = p[mask.ravel() > 0], q[mask.ravel() > 0]
                H = None
                wide = False
    except SystemExit:
        return None
    except Exception:
        return None
    if x is None or y is None or len(x) < 6:
        return None
    sc = matcher.similarity(x, y)
    if not np.isfinite(sc) or abs(sc) < 1e-6:
        return None
    c = (np.array(cur_gray.shape[::-1], dtype=float) - 1) / 2
    if H is None:
        A = np.array([[sc.real, -sc.imag], [sc.imag, sc.real]], dtype=float)
        sh = A @ (c - x.mean(0)) + y.mean(0) - c
        method = "wide_similarity" if wide else "lk_similarity"
        pred = (A @ (x - x.mean(0)).T).T + y.mean(0)
        reproj = float(np.median(np.linalg.norm(pred - y, axis=1)))
        theta = float(np.angle(sc))
        scale = float(abs(sc))
    else:
        sh = cv2.perspectiveTransform(c.reshape(1, 1, 2), H).ravel() - c
        method = "wide_homography" if wide else "lk_homography"
        proj = cv2.perspectiveTransform(x.reshape(-1, 1, 2), H).reshape(-1, 2)
        reproj = float(np.median(np.linalg.norm(proj - y, axis=1)))
        theta = float(np.angle(sc))
        scale = float(abs(sc))
    try:
        hull = cv2.contourArea(cv2.convexHull(x.astype(np.float32)))
        coverage = float(hull / max(1.0, float(ref_gray.size)))
    except Exception:
        coverage = 0.0
    span = float(np.linalg.norm(np.ptp(x, axis=0)))
    span_ok = span >= 0.2 * max(ref_gray.shape)
    n = int(len(x))
    conf_track = float(
        np.clip(
            0.35 * min(1.0, n / 40.0)
            + 0.35 * min(1.0, coverage / 0.20)
            + 0.30 * (1.0 if reproj < 3.0 else max(0.0, 1.0 - (reproj - 3.0) / 10.0)),
            0.0,
            1.0,
        )
    )
    if not span_ok:
        conf_track *= 0.5
    conf_xy = conf_track * (0.85 if H is not None else 0.55)
    conf_s = conf_track * (0.55 if H is not None else 0.25) * (0.7 if coverage > 0.12 else 0.35)
    pose = SimilarityPose(float(sh[0]), float(sh[1]), scale, theta)
    return dict(
        x=float(sh[0]),
        y=float(sh[1]),
        s=scale,
        n=n,
        method=method,
        coverage=coverage,
        reproj=reproj,
        conf_x=conf_xy,
        conf_y=conf_xy,
        conf_s=float(np.clip(conf_s, 0.0, 1.0)),
        conf_track=conf_track,
        H=H,
        wide=bool(wide),
        pose=pose,
    )


class ReferenceTracker:
    def __init__(
        self,
        matcher_path: str,
        history: int = 12,
        min_ok: int = 8,
        soft_rekey_below: int = 14,
        degraded_conf: float = 0.45,
        lost_after_fails: int = 3,
        min_origin_features: int = MIN_ORIGIN_FEATURES,
        match_budget_ms: float = MATCH_BUDGET_MS,
        offline_ignore_match_budget: bool = False,
    ):
        self.matcher = _load_matcher(matcher_path)
        self.history: Deque[FrameRecord] = deque(maxlen=history)
        self.min_ok = min_ok
        self.soft_rekey_below = soft_rekey_below
        self.degraded_conf = degraded_conf
        self.lost_after_fails = lost_after_fails
        self.min_origin_features = min_origin_features
        self.match_budget_ms = match_budget_ms
        # Offline/deterministic replay only: skip wall-clock match deadlines (production unchanged).
        self.offline_ignore_match_budget = bool(offline_ignore_match_budget)
        self._lock = threading.RLock()

        self.origin_gray: Optional[np.ndarray] = None
        self.origin_id: int = -1
        self.origin_t: float = 0.0
        self.origin_ok: bool = False
        self.origin_generation: int = 0  # bumped on every lock attempt; discards stale worker results
        self.current_ref_gray: Optional[np.ndarray] = None
        self.current_ref_id: int = -1
        self.current_ref_t: float = 0.0
        self.pose_to_origin = SimilarityPose()
        self.linked_to_origin = False
        # Whether the *current reference image* sits on an absolute chain to origin.
        # Survives temporary LOST so rematching that ref can restore ABSOLUTE pose.
        self.current_ref_linked = False

        self.state = TrackingState.WAITING_FOR_REFERENCE
        self.consecutive_failures = 0
        self.soft_rekeys = 0
        self.hard_resets = 0
        self.recovered_matches = 0
        self.last_valid: Optional[Measurement] = None
        self.last_valid_t: float = 0.0
        self.state_reason = "init"
        self.ref_change_reason = ""
        self._frame_i = 0
        self._meas_i = 0

    def has_origin(self) -> bool:
        with self._lock:
            return self.origin_ok and self.origin_gray is not None

    def lock_origin(self, frame: np.ndarray, capture_t: float) -> Tuple[bool, int, Measurement]:
        """Acquire origin. Returns (ok, feature_count, measurement). Never fakes TRACKING."""
        with self._lock:
            # Always bump generation so in-flight worker publishes are discarded.
            self.origin_generation += 1
            g = _gray(frame)
            n = count_features(g)
            self._frame_i += 1
            self._meas_i += 1
            fid = self._frame_i
            if n < self.min_origin_features:
                self.origin_gray = None
                self.origin_ok = False
                self.current_ref_gray = None
                self.linked_to_origin = False
                self.current_ref_linked = False
                self.state = TrackingState.WAITING_FOR_REFERENCE
                self.state_reason = f"origin_features_insufficient_{n}"
                m = Measurement(
                    valid=False,
                    n=n,
                    inlier_count=0,
                    capture_t=capture_t,
                    process_start=capture_t,
                    process_end=time.monotonic(),
                    frame_id=fid,
                    measurement_id=self._meas_i,
                    match_method="origin_lock_failed",
                    reason=self.state_reason,
                    tracking_state=TrackingState.WAITING_FOR_REFERENCE,
                    pose_mode=PoseMode.UNKNOWN,
                    absolute_to_origin=False,
                )
                return False, n, m

            self.origin_gray = g
            self.origin_id = fid
            self.origin_t = capture_t
            self.origin_ok = True
            self.current_ref_gray = g.copy()
            self.current_ref_id = fid
            self.current_ref_t = capture_t
            self.pose_to_origin = SimilarityPose()
            self.linked_to_origin = True
            self.current_ref_linked = True
            self.state = TrackingState.TRACKING
            self.state_reason = "origin_lock"
            self.ref_change_reason = "lock_origin"
            self.consecutive_failures = 0
            self.history.clear()
            self.history.append(
                FrameRecord(
                    frame_id=fid,
                    capture_t=capture_t,
                    gray=g.copy(),
                    pose_from_origin=SimilarityPose(),
                    linked_to_origin=True,
                )
            )
            m = Measurement(
                valid=True,
                x=0.0,
                y=0.0,
                s=1.0,
                n=n,
                inlier_count=n,
                capture_t=capture_t,
                process_start=capture_t,
                process_end=time.monotonic(),
                frame_id=fid,
                measurement_id=self._meas_i,
                reference_id=fid,
                match_method="origin_lock",
                conf_x=1.0,
                conf_y=1.0,
                conf_s=0.5,
                conf_track=1.0,
                absolute_to_origin=True,
                pose_mode=PoseMode.ABSOLUTE,
                reason="origin_lock",
                tracking_state=TrackingState.TRACKING,
            )
            self.last_valid = m
            self.last_valid_t = capture_t
            return True, n, m

    def _set_state(self, st: TrackingState, reason: str) -> None:
        if st != self.state:
            self.state_reason = reason
        self.state = st

    def _budget_remaining(self, deadline: float) -> bool:
        if self.offline_ignore_match_budget:
            return True
        return time.monotonic() < deadline

    def process_frame(self, frame: np.ndarray, capture_t: float) -> TrackerSnapshot:
        with self._lock:
            return self._process_frame_locked(frame, capture_t)

    def _process_frame_locked(self, frame: np.ndarray, capture_t: float) -> TrackerSnapshot:
        t_proc0 = time.monotonic()
        budget_deadline = (
            float("inf")
            if self.offline_ignore_match_budget
            else t_proc0 + self.match_budget_ms / 1000.0
        )
        self._frame_i += 1
        self._meas_i += 1
        fid = self._frame_i
        mid = self._meas_i
        g = _gray(frame)
        self.ref_change_reason = ""
        attempts = 0
        breakdown: Dict[str, float] = {}

        if not self.origin_ok or self.current_ref_gray is None:
            self._set_state(TrackingState.WAITING_FOR_REFERENCE, "no_origin")
            m = Measurement(
                valid=False,
                capture_t=capture_t,
                process_start=t_proc0,
                process_end=time.monotonic(),
                frame_id=fid,
                measurement_id=mid,
                reason="no_reference",
                tracking_state=self.state,
                pose_mode=PoseMode.UNKNOWN,
            )
            return self._snap(m)

        # 1) Current ref, LK first (no wide)
        t1 = time.monotonic()
        hit = match_pair(self.matcher, self.current_ref_gray, g, allow_wide=False)
        attempts += 1
        breakdown["current_lk_ms"] = 1000.0 * (time.monotonic() - t1)
        method = "current_ref"
        recovered = False
        relative_only = False

        if hit is None or hit["n"] < self.min_ok or hit["conf_track"] < 0.20:
            # 2) One wide attempt on current ref if budget allows
            if self._budget_remaining(budget_deadline):
                t2 = time.monotonic()
                hit_w = match_pair(self.matcher, self.current_ref_gray, g, allow_wide=True)
                attempts += 1
                breakdown["current_wide_ms"] = 1000.0 * (time.monotonic() - t2)
                if hit_w is not None and hit_w["n"] >= self.min_ok and hit_w["conf_track"] >= 0.20:
                    hit = hit_w

        if hit is None or hit["n"] < self.min_ok or hit["conf_track"] < 0.20:
            self._set_state(TrackingState.RELOCALIZING, "current_ref_fail")
            t3 = time.monotonic()
            hit, method, relative_only = self._relocalize(g, budget_deadline)
            attempts += 1
            breakdown["history_ms"] = 1000.0 * (time.monotonic() - t3)
            recovered = hit is not None
            # Count only absolute restorations as genuine recoveries.
            if recovered and not relative_only:
                self.recovered_matches += 1

        t_proc1 = time.monotonic()
        breakdown["total_ms"] = 1000.0 * (t_proc1 - t_proc0)

        if hit is None:
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.lost_after_fails:
                self._set_state(TrackingState.LOST, "persistent_match_fail")
                self.linked_to_origin = False
            else:
                self._set_state(TrackingState.DEGRADED, "match_fail")
            m = Measurement(
                valid=False,
                capture_t=capture_t,
                process_start=t_proc0,
                process_end=t_proc1,
                frame_id=fid,
                measurement_id=mid,
                reference_id=self.current_ref_id,
                reference_age_ms=1000.0 * max(0.0, capture_t - self.current_ref_t),
                match_method=method,
                reason="match_failed",
                tracking_state=self.state,
                pose_mode=PoseMode.UNKNOWN,
                absolute_to_origin=False,
                match_attempts=attempts,
                latency_breakdown_ms=breakdown,
            )
            self.history.append(FrameRecord(frame_id=fid, capture_t=capture_t, gray=g.copy()))
            return self._snap(m)

        local_pose: SimilarityPose = hit["pose"]
        if relative_only or not self.current_ref_linked:
            # Relative-only: report local delta; not absolute PD
            x_out, y_out, s_out = local_pose.as_xy_s()
            pose_mode = PoseMode.RELATIVE
            absolute = False
            composed = None
            self.linked_to_origin = False
        else:
            # Rematching an absolutely-anchored current ref restores the chain.
            self.linked_to_origin = True
            composed = self.pose_to_origin.compose(local_pose)
            x_out, y_out, s_out = composed.as_xy_s()
            pose_mode = PoseMode.ABSOLUTE
            absolute = True

        conf_track = float(hit["conf_track"])
        if conf_track < self.degraded_conf:
            self._set_state(TrackingState.DEGRADED, "low_confidence")
        else:
            self._set_state(TrackingState.TRACKING, "match_ok")

        self.consecutive_failures = 0
        m = Measurement(
            valid=True,
            x=float(x_out),
            y=float(y_out),
            s=float(s_out),
            n=int(hit["n"]),
            capture_t=capture_t,
            process_start=t_proc0,
            process_end=t_proc1,
            frame_id=fid,
            measurement_id=mid,
            reference_id=self.current_ref_id,
            reference_age_ms=1000.0 * max(0.0, capture_t - self.current_ref_t),
            match_method=hit["method"] + (f"+{method}" if recovered else ""),
            inlier_count=int(hit["n"]),
            spatial_coverage=float(hit["coverage"]),
            reprojection_error=float(hit["reproj"]),
            conf_x=float(hit["conf_x"]),
            conf_y=float(hit["conf_y"]),
            conf_s=float(hit["conf_s"]) * (1.0 if absolute else 0.3),
            conf_track=conf_track,
            absolute_to_origin=absolute,
            pose_mode=pose_mode,
            reason="recovered_relative" if relative_only else ("recovered" if recovered else "ok"),
            tracking_state=self.state,
            match_attempts=attempts,
            latency_breakdown_ms=breakdown,
        )
        if absolute:
            self.last_valid = m
            self.last_valid_t = capture_t

        # Soft rekey: advance current ref when thin inliers OR large local motion,
        # keeping an absolute chain without forcing a match back to a distant origin.
        # Never soft-rekey onto a wide-only match (high false-lock risk).
        large_motion = abs(local_pose.tx) > 25.0 or abs(local_pose.ty) > 25.0
        if (
            absolute
            and composed is not None
            and conf_track >= self.degraded_conf
            and not hit.get("wide")
            and (hit["n"] < self.soft_rekey_below or large_motion)
        ):
            self.pose_to_origin = composed
            self.current_ref_gray = g.copy()
            self.current_ref_id = fid
            self.current_ref_t = capture_t
            self.current_ref_linked = True
            self.soft_rekeys += 1
            self.ref_change_reason = (
                "soft_rekey_thin_inliers" if hit["n"] < self.soft_rekey_below else "soft_rekey_large_motion"
            )

        self.history.append(
            FrameRecord(
                frame_id=fid,
                capture_t=capture_t,
                gray=g.copy(),
                pose_from_origin=composed if absolute else None,
                linked_to_origin=absolute,
            )
        )
        return self._snap(m)

    def _relocalize(
        self, g: np.ndarray, budget_deadline: float
    ) -> Tuple[Optional[Dict[str, Any]], str, bool]:
        """Try origin, then recent history (including immediately previous frame).

        Returns (hit, method, relative_only). Prefer absolute restoration; never
        promote an unlinked history match to absolute.
        """
        # 0) Rematch original reference while budget remains (restores ABSOLUTE).
        if self.origin_gray is not None and self._budget_remaining(budget_deadline):
            hit = match_pair(self.matcher, self.origin_gray, g, allow_wide=False)
            if (
                hit is not None
                and hit["n"] >= self.min_ok
                and hit["conf_track"] >= 0.30
                and abs(hit["x"]) <= 120
                and abs(hit["y"]) <= 120
                and 0.5 <= hit["s"] <= 2.0
            ):
                self.current_ref_gray = self.origin_gray.copy()
                self.current_ref_id = self.origin_id
                self.current_ref_t = self.origin_t
                self.pose_to_origin = SimilarityPose()
                self.linked_to_origin = True
                self.current_ref_linked = True
                self.ref_change_reason = "relocalize_via_origin"
                return hit, "origin_relocalize", False

        # Current frame NOT yet in history — newest-first (fixes former [:-1] bug).
        recent = list(reversed(self.history))[:HISTORY_FALLBACK_MAX]
        # Prefer absolutely-linked candidates before unknown ones.
        candidates = [r for r in recent if r.linked_to_origin] + [
            r for r in recent if not r.linked_to_origin
        ]
        for rec in candidates:
            if not self._budget_remaining(budget_deadline):
                break
            hit = match_pair(
                self.matcher, rec.gray, g, allow_wide=HISTORY_ALLOW_WIDE
            )
            if hit is None or hit["n"] < self.min_ok or hit["conf_track"] < 0.30:
                continue
            if abs(hit["x"]) > 120 or abs(hit["y"]) > 120 or hit["s"] < 0.5 or hit["s"] > 2.0:
                continue
            if rec.linked_to_origin and rec.pose_from_origin is not None:
                self.current_ref_gray = rec.gray.copy()
                self.current_ref_id = rec.frame_id
                self.current_ref_t = rec.capture_t
                self.pose_to_origin = rec.pose_from_origin
                self.linked_to_origin = True
                self.current_ref_linked = True
                self.ref_change_reason = f"relocalize_via_frame_{rec.frame_id}"
                return hit, "history_relocalize", False
            # Unlinked history: one-shot RELATIVE measurement only.
            # Do NOT adopt as current_ref — that would permanently demote ABSOLUTE.
            self.ref_change_reason = f"relative_only_via_frame_{rec.frame_id}"
            return hit, "history_relative_only", True
        return None, "relocalize_failed", True

    def clear_origin(self) -> None:
        with self._lock:
            self.origin_ok = False
            self.origin_gray = None
            self.current_ref_gray = None
            self.linked_to_origin = False
            self.current_ref_linked = False
            self.state = TrackingState.WAITING_FOR_REFERENCE
            self.state_reason = "origin_cleared"

    def _snap(self, m: Measurement) -> TrackerSnapshot:
        now = time.monotonic()
        age = (now - self.last_valid_t) if self.last_valid_t > 0 else float("inf")
        return TrackerSnapshot(
            state=self.state,
            measurement=m,
            last_valid=self.last_valid,
            consecutive_failures=self.consecutive_failures,
            time_since_last_valid=age,
            soft_rekeys=self.soft_rekeys,
            hard_resets=self.hard_resets,
            recovered_matches=self.recovered_matches,
            state_reason=self.state_reason,
            ref_change_reason=self.ref_change_reason,
            origin_ok=self.origin_ok,
        )


class LatestFrameQueue:
    def __init__(self):
        self._lock = threading.Lock()
        self._item: Optional[Tuple[int, float, np.ndarray]] = None
        self._seq = 0
        self.dropped = 0

    def push(self, frame: np.ndarray, capture_t: float) -> int:
        with self._lock:
            if self._item is not None:
                self.dropped += 1
            self._seq += 1
            self._item = (self._seq, capture_t, frame.copy())
            return self._seq

    def take(self) -> Optional[Tuple[int, float, np.ndarray]]:
        with self._lock:
            item = self._item
            self._item = None
            return item


class VisionWorker:
    def __init__(self, tracker: ReferenceTracker):
        self.tracker = tracker
        self.queue = LatestFrameQueue()
        self._lock = threading.Lock()
        self._latest: Optional[TrackerSnapshot] = None
        self._latest_id: int = -1
        self._stop = threading.Event()
        self._alive = True
        self._thread = threading.Thread(target=self._loop, name="wall_hover_vision", daemon=True)
        self._error: Optional[str] = None

    def start(self) -> None:
        self._thread.start()

    def stop(self, join_timeout: float = 0.05) -> None:
        """Signal stop; do not block landing on a long join."""
        self._stop.set()
        self._thread.join(timeout=join_timeout)

    def submit(self, frame: np.ndarray, capture_t: Optional[float] = None) -> int:
        return self.queue.push(frame, time.monotonic() if capture_t is None else capture_t)

    def latest(self) -> Optional[TrackerSnapshot]:
        with self._lock:
            return self._latest

    def take_new(self) -> Optional[TrackerSnapshot]:
        """Return latest snapshot only if not yet consumed (by measurement_id)."""
        with self._lock:
            if self._latest is None:
                return None
            mid = self._latest.measurement.measurement_id
            if mid == self._latest_id:
                return None
            self._latest_id = mid
            return self._latest

    def worker_ok(self) -> bool:
        return self._alive and self._error is None and self._thread.is_alive()

    def lock_origin(self, frame: np.ndarray, capture_t: float) -> Tuple[bool, int]:
        """Synchronized with worker: pause processing overwrite during lock."""
        with self.tracker._lock:
            ok, n, m = self.tracker.lock_origin(frame, capture_t)
            snap = self.tracker._snap(m)
        with self._lock:
            self._latest = snap
            self._latest_id = -1  # force control to see new origin result
        return ok, n

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                item = self.queue.take()
                if item is None:
                    time.sleep(0.001)
                    continue
                _seq, capture_t, frame = item
                # Skip processing if origin not ready — avoid overwriting failed lock
                if not self.tracker.has_origin():
                    continue
                with self.tracker._lock:
                    gen = self.tracker.origin_generation
                snap = self.tracker.process_frame(frame, capture_t)
                # Discard if lock_origin ran (failed or new) while we processed.
                with self.tracker._lock:
                    still = self.tracker.origin_generation == gen and self.tracker.origin_ok
                if not still:
                    continue
                with self._lock:
                    self._latest = snap
        except Exception as e:
            self._alive = False
            self._error = repr(e)
            with self._lock:
                self._latest = TrackerSnapshot(
                    state=TrackingState.LOST,
                    measurement=Measurement(
                        valid=False,
                        reason=f"worker_exception:{e!r}",
                        tracking_state=TrackingState.LOST,
                        pose_mode=PoseMode.UNKNOWN,
                    ),
                    last_valid=None,
                    consecutive_failures=999,
                    time_since_last_valid=float("inf"),
                    soft_rekeys=0,
                    hard_resets=0,
                    recovered_matches=0,
                    state_reason="worker_crash",
                    origin_ok=False,
                )


class OriginalHardRekeyTracker:
    """Baseline: on fail, lock current and report synthetic ok x=0,y=0,s=1."""

    def __init__(self, matcher_path: str, min_ok: int = 8):
        from rise10 import Anchor, PluginRise

        gains = dict(
            target_px=0,
            kp=0.25,
            kv=0.12,
            kp_y=0.5,
            kv_y=0.2,
            ks=160.0,
            kvs=8.0,
            limit=30,
            thr_up=30,
            thr_down=40,
        )
        self.rise = PluginRise(matcher_path, **gains)
        self.anchor = Anchor(self.rise)
        self.min_ok = min_ok
        self.hard_resets = 0
        self.consecutive_failures = 0
        self.max_fail_streak = 0
        self.valid_count = 0
        self.synthetic_count = 0
        self.total = 0
        self.process_ms: List[float] = []

    def lock(self, frame: np.ndarray) -> int:
        return self.anchor.lock(frame)

    def update(self, frame: np.ndarray) -> Dict[str, Any]:
        t0 = time.monotonic()
        self.total += 1
        m = self.anchor.update(frame)
        if not m["ok"]:
            self.consecutive_failures += 1
            self.max_fail_streak = max(self.max_fail_streak, self.consecutive_failures)
            self.hard_resets += 1
            n_re = self.anchor.lock(frame)
            self.synthetic_count += 1
            m = dict(ok=True, x=0.0, y=0.0, s=1.0, n=n_re, synthetic=True)
        else:
            self.consecutive_failures = 0
            self.valid_count += 1
            m = dict(m, synthetic=False)
        self.process_ms.append(1000.0 * (time.monotonic() - t0))
        return m
