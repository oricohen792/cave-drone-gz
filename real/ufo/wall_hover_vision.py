"""Wall-hover vision: explicit tracking validity, reference history, async worker.

Monocular image motion (x, y, s) is *not* physical state. Scale especially can latch onto
distant scenery (e.g. through a window) and must carry a separate confidence. This module
never invents a successful measurement (x=0,y=0,s=1) on match failure.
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
    TRACKING = "TRACKING"
    DEGRADED = "DEGRADED"
    LOST = "LOST"
    RELOCALIZING = "RELOCALIZING"


@dataclass
class Measurement:
    """One vision observation. Invalid measurements must not drive PD as if ok."""

    valid: bool
    x: float = 0.0
    y: float = 0.0
    s: float = 1.0
    n: int = 0
    capture_t: float = 0.0  # monotonic
    process_start: float = 0.0
    process_end: float = 0.0
    frame_id: int = 0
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
    reason: str = ""
    tracking_state: TrackingState = TrackingState.LOST

    @property
    def processing_duration_ms(self) -> float:
        if self.process_end <= self.process_start:
            return 0.0
        return 1000.0 * (self.process_end - self.process_start)

    def age_ms(self, now: float) -> float:
        if self.capture_t <= 0:
            return float("inf")
        return 1000.0 * max(0.0, now - self.capture_t)


@dataclass
class FrameRecord:
    frame_id: int
    capture_t: float
    gray: np.ndarray
    bgr: Optional[np.ndarray] = None
    x_abs: float = 0.0  # cumulative image offset vs origin when known
    y_abs: float = 0.0
    s_abs: float = 1.0
    linked_to_origin: bool = False


@dataclass
class TrackerSnapshot:
    state: TrackingState
    measurement: Measurement
    last_valid: Optional[Measurement]
    consecutive_failures: int
    time_since_last_valid: float
    soft_rekeys: int
    hard_resets: int  # explicit origin re-locks only (not silent synthetic ok)
    recovered_matches: int
    state_reason: str = ""
    ref_change_reason: str = ""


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


def match_pair(matcher, ref_gray: np.ndarray, cur_gray: np.ndarray) -> Optional[Dict[str, Any]]:
    """Run wall_flow-style fit; return metrics or None. Never fabricates success."""
    try:
        wide, x, y, H = matcher.fit(ref_gray, cur_gray)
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
        # Affine residual proxy
        pred = (A @ (x - x.mean(0)).T).T + y.mean(0)
        reproj = float(np.median(np.linalg.norm(pred - y, axis=1)))
    else:
        sh = cv2.perspectiveTransform(c.reshape(1, 1, 2), H).ravel() - c
        method = "wide_homography" if wide else "lk_homography"
        proj = cv2.perspectiveTransform(x.reshape(-1, 1, 2), H).reshape(-1, 2)
        reproj = float(np.median(np.linalg.norm(proj - y, axis=1)))
    try:
        hull = cv2.contourArea(cv2.convexHull(x.astype(np.float32)))
        coverage = float(hull / max(1.0, float(ref_gray.size)))
    except Exception:
        coverage = 0.0
    span = float(np.linalg.norm(np.ptp(x, axis=0)))
    span_ok = span >= 0.2 * max(ref_gray.shape)
    n = int(len(x))
    # Confidences: geometric support vs. claiming physical meaning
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
    # Translation cues need inliers + coverage; scale needs a nearby textured plane
    conf_xy = conf_track * (0.85 if H is not None else 0.55)
    # Scale is least trustworthy monocularly (window / far scenery)
    conf_s = conf_track * (0.55 if H is not None else 0.25) * (0.7 if coverage > 0.12 else 0.35)
    return dict(
        x=float(sh[0]),
        y=float(sh[1]),
        s=float(abs(sc)),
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
    )


class ReferenceTracker:
    """Original + current tracking reference, frame history, no silent zero-ok resets."""

    def __init__(
        self,
        matcher_path: str,
        history: int = 12,
        min_ok: int = 8,
        soft_rekey_below: int = 14,
        degraded_conf: float = 0.45,
        lost_after_fails: int = 3,
    ):
        self.matcher = _load_matcher(matcher_path)
        self.history: Deque[FrameRecord] = deque(maxlen=history)
        self.min_ok = min_ok
        self.soft_rekey_below = soft_rekey_below
        self.degraded_conf = degraded_conf
        self.lost_after_fails = lost_after_fails

        self.origin_gray: Optional[np.ndarray] = None
        self.origin_id: int = -1
        self.origin_t: float = 0.0
        self.current_ref_gray: Optional[np.ndarray] = None
        self.current_ref_id: int = -1
        self.current_ref_t: float = 0.0
        self.off = np.zeros(2, dtype=float)
        self.scale = 1.0
        self.linked_to_origin = False

        self.state = TrackingState.LOST
        self.consecutive_failures = 0
        self.soft_rekeys = 0
        self.hard_resets = 0
        self.recovered_matches = 0
        self.last_valid: Optional[Measurement] = None
        self.last_valid_t: float = 0.0
        self.state_reason = "init"
        self.ref_change_reason = ""
        self._frame_i = 0

    def has_origin(self) -> bool:
        return self.origin_gray is not None

    def lock_origin(self, frame: np.ndarray, capture_t: float) -> int:
        g = _gray(frame)
        pts = cv2.goodFeaturesToTrack(g, 300, 0.01, 10, blockSize=5)
        n = 0 if pts is None else len(pts)
        self._frame_i += 1
        self.origin_gray = g
        self.origin_id = self._frame_i
        self.origin_t = capture_t
        self.current_ref_gray = g.copy()
        self.current_ref_id = self._frame_i
        self.current_ref_t = capture_t
        self.off[:] = 0.0
        self.scale = 1.0
        self.linked_to_origin = True
        self.state = TrackingState.TRACKING
        self.state_reason = "origin_lock"
        self.ref_change_reason = "lock_origin"
        self.consecutive_failures = 0
        self.history.clear()
        self.history.append(
            FrameRecord(
                frame_id=self._frame_i,
                capture_t=capture_t,
                gray=g.copy(),
                linked_to_origin=True,
            )
        )
        return n

    def _set_state(self, st: TrackingState, reason: str) -> None:
        if st != self.state:
            self.state_reason = reason
        self.state = st

    def process_frame(self, frame: np.ndarray, capture_t: float) -> TrackerSnapshot:
        t_proc0 = time.monotonic()
        self._frame_i += 1
        fid = self._frame_i
        g = _gray(frame)
        self.ref_change_reason = ""

        if self.current_ref_gray is None:
            m = Measurement(
                valid=False,
                capture_t=capture_t,
                process_start=t_proc0,
                process_end=time.monotonic(),
                frame_id=fid,
                reason="no_reference",
                tracking_state=TrackingState.LOST,
            )
            self._set_state(TrackingState.LOST, "no_reference")
            return self._snap(m)

        # 1) Match against current tracking reference
        hit = match_pair(self.matcher, self.current_ref_gray, g)
        method = "current_ref"
        recovered = False
        if hit is None or hit["n"] < self.min_ok or hit["conf_track"] < 0.20:
            # 2) Relocalize via recent frames (relative continuity only)
            self._set_state(TrackingState.RELOCALIZING, "current_ref_fail")
            hit, method = self._relocalize(g)
            recovered = hit is not None
            if recovered:
                self.recovered_matches += 1

        t_proc1 = time.monotonic()
        if hit is None:
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.lost_after_fails:
                self._set_state(TrackingState.LOST, "persistent_match_fail")
            else:
                self._set_state(TrackingState.DEGRADED, "match_fail")
            m = Measurement(
                valid=False,
                capture_t=capture_t,
                process_start=t_proc0,
                process_end=t_proc1,
                frame_id=fid,
                reference_id=self.current_ref_id,
                reference_age_ms=1000.0 * max(0.0, capture_t - self.current_ref_t),
                match_method=method,
                reason="match_failed",
                tracking_state=self.state,
                # keep last known pose numbers for logging only — valid=False
                x=float(self.off[0]) if self.last_valid else 0.0,
                y=float(self.off[1]) if self.last_valid else 0.0,
                s=float(self.scale) if self.last_valid else 1.0,
                absolute_to_origin=False,
            )
            self.history.append(FrameRecord(frame_id=fid, capture_t=capture_t, gray=g.copy()))
            return self._snap(m)

        # Compose absolute-from-origin estimate only while the chain is intact
        x_abs = float(self.off[0] + hit["x"])
        y_abs = float(self.off[1] + hit["y"])
        s_abs = float(self.scale * hit["s"])
        absolute = bool(self.linked_to_origin) and not recovered

        conf_track = float(hit["conf_track"])
        if conf_track < self.degraded_conf:
            self._set_state(TrackingState.DEGRADED, "low_confidence")
        else:
            self._set_state(TrackingState.TRACKING, "match_ok")

        self.consecutive_failures = 0
        m = Measurement(
            valid=True,
            x=x_abs,
            y=y_abs,
            s=s_abs,
            n=int(hit["n"]),
            capture_t=capture_t,
            process_start=t_proc0,
            process_end=t_proc1,
            frame_id=fid,
            reference_id=self.current_ref_id,
            reference_age_ms=1000.0 * max(0.0, capture_t - self.current_ref_t),
            match_method=hit["method"] + (f"+{method}" if recovered else ""),
            inlier_count=int(hit["n"]),
            spatial_coverage=float(hit["coverage"]),
            reprojection_error=float(hit["reproj"]),
            conf_x=float(hit["conf_x"]),
            conf_y=float(hit["conf_y"]),
            conf_s=float(hit["conf_s"]) * (1.0 if absolute else 0.4),
            conf_track=conf_track,
            absolute_to_origin=absolute,
            reason="recovered" if recovered else "ok",
            tracking_state=self.state,
        )
        self.last_valid = m
        self.last_valid_t = capture_t

        # Soft rekey: thin but good — carry offset, do not zero error
        if hit["n"] < self.soft_rekey_below and conf_track >= self.degraded_conf:
            self.off[0] = x_abs
            self.off[1] = y_abs
            self.scale = s_abs
            self.current_ref_gray = g.copy()
            self.current_ref_id = fid
            self.current_ref_t = capture_t
            self.soft_rekeys += 1
            self.ref_change_reason = "soft_rekey_thin_inliers"
            # soft rekey breaks direct pixel link to origin image but keeps accumulated offset
            # linked_to_origin stays True for accumulated pose bookkeeping

        self.history.append(
            FrameRecord(
                frame_id=fid,
                capture_t=capture_t,
                gray=g.copy(),
                x_abs=x_abs,
                y_abs=y_abs,
                s_abs=s_abs,
                linked_to_origin=absolute,
            )
        )
        return self._snap(m)

    def _relocalize(self, g: np.ndarray) -> Tuple[Optional[Dict[str, Any]], str]:
        # Newest history first; require geometric consistency with last_valid if present
        for rec in reversed(list(self.history)[:-1]):
            hit = match_pair(self.matcher, rec.gray, g)
            if hit is None or hit["n"] < self.min_ok:
                continue
            if hit["conf_track"] < 0.30:
                continue
            if self.last_valid is not None:
                # Relative step from last history pose should be finite / not absurd
                dx = abs(hit["x"])
                dy = abs(hit["y"])
                if dx > 120 or dy > 120 or hit["s"] < 0.5 or hit["s"] > 2.0:
                    continue
            # Adopt this history frame as current ref; keep accumulated off from that frame
            self.current_ref_gray = rec.gray.copy()
            self.current_ref_id = rec.frame_id
            self.current_ref_t = rec.capture_t
            if rec.linked_to_origin:
                self.off[0] = rec.x_abs
                self.off[1] = rec.y_abs
                self.scale = rec.s_abs
                self.linked_to_origin = True
            else:
                # Unknown link to origin — relative tracking only
                self.off[:] = 0.0
                self.scale = 1.0
                self.linked_to_origin = False
            self.ref_change_reason = f"relocalize_via_frame_{rec.frame_id}"
            return hit, "history_relocalize"
        return None, "relocalize_failed"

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
        )


class LatestFrameQueue:
    """Single-slot latest-frame queue; older unprocessed frames are dropped."""

    def __init__(self):
        self._lock = threading.Lock()
        self._item: Optional[Tuple[int, float, np.ndarray]] = None
        self._seq = 0

    def push(self, frame: np.ndarray, capture_t: float) -> int:
        with self._lock:
            self._seq += 1
            self._item = (self._seq, capture_t, frame.copy())
            return self._seq

    def take(self) -> Optional[Tuple[int, float, np.ndarray]]:
        with self._lock:
            item = self._item
            self._item = None
            return item


class VisionWorker:
    """Background matcher; control loop only reads latest Measurement under a lock."""

    def __init__(self, tracker: ReferenceTracker):
        self.tracker = tracker
        self.queue = LatestFrameQueue()
        self._lock = threading.Lock()
        self._latest: Optional[TrackerSnapshot] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="wall_hover_vision", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def submit(self, frame: np.ndarray, capture_t: Optional[float] = None) -> int:
        return self.queue.push(frame, time.monotonic() if capture_t is None else capture_t)

    def latest(self) -> Optional[TrackerSnapshot]:
        with self._lock:
            return self._latest

    def lock_origin(self, frame: np.ndarray, capture_t: float) -> int:
        n = self.tracker.lock_origin(frame, capture_t)
        snap = self.tracker._snap(
            Measurement(
                valid=True,
                x=0.0,
                y=0.0,
                s=1.0,
                n=n,
                capture_t=capture_t,
                process_start=capture_t,
                process_end=capture_t,
                frame_id=self.tracker.origin_id,
                reference_id=self.tracker.origin_id,
                match_method="origin_lock",
                inlier_count=n,
                conf_x=1.0,
                conf_y=1.0,
                conf_s=0.5,  # scale not yet informative
                conf_track=1.0,
                absolute_to_origin=True,
                reason="origin_lock",
                tracking_state=TrackingState.TRACKING,
            )
        )
        with self._lock:
            self._latest = snap
        return n

    def _loop(self) -> None:
        while not self._stop.is_set():
            item = self.queue.take()
            if item is None:
                time.sleep(0.001)
                continue
            _seq, capture_t, frame = item
            snap = self.tracker.process_frame(frame, capture_t)
            with self._lock:
                self._latest = snap


# --- Offline helpers: original hard-rekey synthetic-ok behavior for comparison ---


class OriginalHardRekeyTracker:
    """Replicates wall_hover hard-rekey: on fail, lock current and report ok x=0,y=0,s=1."""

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
            m = dict(ok=True, x=0.0, y=0.0, s=1.0, n=n_re, synthetic=True)
        else:
            self.consecutive_failures = 0
            self.valid_count += 1
            m = dict(m, synthetic=False)
        self.process_ms.append(1000.0 * (time.monotonic() - t0))
        return m
