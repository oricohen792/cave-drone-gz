"""Offline replay / comparison for wall_hover (no motors, no physical drone).

Modes:
  A) perception-only — every recorded frame, matching quality independent of real-time
  B) realtime-controller — simulate frame arrival, vision latency, latest-frame queue,
     control ticks, freshness, hover confirm, timeout/landing using production logic

  python wall_hover_replay.py --compare
  python wall_hover_replay.py --flight 153420 --mode both
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from wall_hover_vision import (
    OriginalHardRekeyTracker,
    PoseMode,
    ReferenceTracker,
    TrackingState,
    VisionWorker,
)
from wall_hover_runtime import (
    CONTROL_PERIOD_S,
    HOVER_CONFIRM_STREAK,
    MEASUREMENT_STALE_MS as RT_STALE_MS,
    TRACK_LOST_LAND_S,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MATCHER = os.path.join(HERE, "wall_flow_v3.py")
RESULTS = os.path.join(HERE, "results", "20261214")
DEFAULT_FLIGHTS = ["101247", "130440", "133103", "133138", "153420"]
FRAME_RE = re.compile(r"_t(\d+\.\d+)\.jpg$")

# Prefer runtime constant; vision may not export it.
STALE_MS = float(RT_STALE_MS)


def na(x):
    return "N/A" if x is None else x


def load_frames(flight_id: str) -> List[Tuple[float, str, Any]]:
    folder = os.path.join(RESULTS, f"20261214-{flight_id}-wallhover-frames")
    paths = sorted(glob.glob(os.path.join(folder, "*.jpg")))
    out = []
    for p in paths:
        m = FRAME_RE.search(os.path.basename(p))
        if not m:
            continue
        t = float(m.group(1))
        im = cv2.imread(p)
        if im is None:
            continue
        out.append((t, p, im))
    return out


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def percentile(xs: List[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[i]


def _stats(xs: List[float]) -> Dict[str, float]:
    if not xs:
        return dict(med=float("nan"), p95=float("nan"), mx=float("nan"))
    return dict(med=statistics.median(xs), p95=percentile(xs, 95), mx=max(xs))


# ---------------------------------------------------------------------------
# A) Perception-only
# ---------------------------------------------------------------------------

def run_perception_original(frames, matcher) -> Dict:
    tr = OriginalHardRekeyTracker(matcher)
    if not frames:
        return {}
    tr.lock(frames[0][2])
    synth_ok = 0
    for _t, _p, im in frames[1:]:
        m = tr.update(im)
        if m.get("synthetic"):
            synth_ok += 1
    return dict(
        mode="perception_original",
        frames=len(frames),
        raw_valid_pct=pct(tr.valid_count, max(1, tr.total)),
        hard_resets=tr.hard_resets,
        synthetic_ok_frames=synth_ok,
        # Original never had a genuine hover declaration path in offline replay
        hover_declarations="N/A",
        false_hover_declarations="N/A",
        recovered=0,
        proc=_stats(tr.process_ms),
        note="synthetic_ok is hard-rekey, not a hover declaration",
    )


def run_perception_modified(frames, matcher) -> Dict:
    tr = ReferenceTracker(matcher)
    if not frames:
        return {}
    t0, _, im0 = frames[0]
    base = time.monotonic()
    ok, n, _m = tr.lock_origin(im0, base)
    if not ok:
        return dict(
            mode="perception_modified",
            frames=len(frames),
            origin_ok=False,
            origin_features=n,
            raw_valid_pct=0.0,
            absolute_pct=0.0,
            relative_pct=0.0,
            hover_declarations="N/A",
            false_hover_declarations="N/A",
            proc=_stats([]),
        )

    valid = abs_n = rel_n = total = 0
    fail_streak = max_fail = 0
    max_gap_s = 0.0
    gap_start = None
    proc = []
    attempts = []
    breakdown_keys = ("current_lk_ms", "current_wide_ms", "history_ms", "total_ms")
    breakdown_acc = {k: [] for k in breakdown_keys}

    for t, _p, im in frames[1:]:
        total += 1
        cap = base + (t - t0)
        snap = tr.process_frame(im, cap)
        mm = snap.measurement
        proc.append(mm.processing_duration_ms)
        attempts.append(mm.match_attempts)
        for k in breakdown_keys:
            if k in mm.latency_breakdown_ms:
                breakdown_acc[k].append(mm.latency_breakdown_ms[k])
        if mm.valid:
            valid += 1
            fail_streak = 0
            gap_start = None
            if mm.pose_mode == PoseMode.ABSOLUTE and mm.absolute_to_origin:
                abs_n += 1
            elif mm.pose_mode == PoseMode.RELATIVE:
                rel_n += 1
        else:
            fail_streak += 1
            max_fail = max(max_fail, fail_streak)
            if gap_start is None:
                gap_start = t
            else:
                max_gap_s = max(max_gap_s, t - gap_start)

    return dict(
        mode="perception_modified",
        frames=len(frames),
        origin_ok=True,
        origin_features=n,
        raw_valid_pct=pct(valid, max(1, total)),
        absolute_pct=pct(abs_n, max(1, total)),
        relative_pct=pct(rel_n, max(1, total)),
        hard_resets=tr.hard_resets,
        soft_rekeys=tr.soft_rekeys,
        recovered=tr.recovered_matches,
        longest_fail_frames=max_fail,
        longest_no_valid_s=max_gap_s,
        match_attempts_med=statistics.median(attempts) if attempts else float("nan"),
        hover_declarations="N/A",  # perception-only does not run hover logic
        false_hover_declarations="N/A",  # no ground truth
        proc=_stats(proc),
        latency_current_lk_p95=percentile(breakdown_acc["current_lk_ms"], 95),
        latency_current_wide_p95=percentile(breakdown_acc["current_wide_ms"], 95),
        latency_history_p95=percentile(breakdown_acc["history_ms"], 95),
        latency_total_p95=percentile(breakdown_acc["total_ms"], 95),
    )


# ---------------------------------------------------------------------------
# B) Real-time controller replay (virtual timeline + production helpers)
# ---------------------------------------------------------------------------

def run_realtime_controller(frames, matcher, control_period=CONTROL_PERIOD_S) -> Dict:
    """Simulate control ticks with production VisionWorker + freshness/land/hover rules.

    Uses wall-clock vision processing; virtual time for frame arrival and control.
    No physical drone.
    """
    if len(frames) < 2:
        return {}

    class MockDrone:
        def __init__(self):
            self.lock = __import__("threading").Lock()
            self.sticks = dict(roll=128, pitch=128, thr=128, yaw=128)
            self.armed = False
            self.emergencies = 0
            self.tx_lock = __import__("threading").Lock()
            self.tx_log = dict(seq=0, t_mono=0.0, ok=True, roll=0, pitch=0, thr=0)

        def emergency(self):
            self.emergencies += 1

        def note_stick_request(self):
            pass

    tracker = ReferenceTracker(matcher)
    vision = VisionWorker(tracker)
    vision.start()
    drone = MockDrone()

    t0_rec = frames[0][0]
    # Virtual time starts at 0; map recording timestamps to virtual seconds.
    v_t = 0.0
    frame_i = 0
    origin_locked = False
    last_usable_v: Optional[float] = None
    last_consumed_mid = -1
    hover_streak = 0
    confirmed_hover = False
    hover_decls = 0
    land_reason = None
    land_v_t = None
    lost_detect_v = None
    dropped = 0
    ages = []
    proc = []
    fresh_usable = 0
    abs_avail = 0
    rel_only = 0
    control_ticks = 0
    max_ctrl_delay = 0.0
    max_gap_no_usable = 0.0
    gap_start = None
    recovery_attempts = 0
    recovery_success = 0
    last_state = TrackingState.WAITING_FOR_REFERENCE

    # Seed first frame as origin attempt at v_t=0
    wall0 = time.monotonic()
    ok, n = vision.lock_origin(frames[0][2], wall0)
    if ok:
        origin_locked = True
        last_usable_v = 0.0
    else:
        vision.stop(0.05)
        return dict(
            mode="realtime_controller",
            origin_ok=False,
            origin_features=n,
            land_reason="no usable reference",
            hover_declarations=0,
            false_hover_declarations="N/A",
        )

    frame_i = 1
    next_ctrl = control_period
    end_v = frames[-1][0] - t0_rec + 1.0

    while v_t <= end_v and land_reason is None:
        # Arrive frames whose recording time <= virtual time
        while frame_i < len(frames) and (frames[frame_i][0] - t0_rec) <= v_t + 1e-9:
            vision.submit(frames[frame_i][2], time.monotonic())
            frame_i += 1
            dropped = vision.queue.dropped

        # Control tick
        if v_t + 1e-9 >= next_ctrl:
            tick_start = time.monotonic()
            control_ticks += 1
            snap = vision.take_new()
            now_wall = time.monotonic()
            if snap is not None:
                m = snap.measurement
                mid = m.measurement_id
                if mid == last_consumed_mid:
                    snap = None  # should not happen with take_new
                else:
                    last_consumed_mid = mid
                    proc.append(m.processing_duration_ms)
                    # Age in virtual time approximates capture→now if we stamp submit with wall
                    # Use processing duration + queue delay proxy: age from measurement.
                    age = m.age_ms(now_wall)
                    ages.append(age)
                    if m.pose_mode == PoseMode.RELATIVE:
                        rel_only += 1
                    usable = m.usable_for_absolute_pd(now_wall, STALE_MS)
                    if usable:
                        fresh_usable += 1
                        abs_avail += 1
                        last_usable_v = v_t
                        gap_start = None
                        if snap.state == TrackingState.TRACKING:
                            hover_streak += 1
                            if hover_streak >= HOVER_CONFIRM_STREAK and not confirmed_hover:
                                confirmed_hover = True
                                hover_decls += 1
                        else:
                            hover_streak = 0
                            confirmed_hover = False
                    else:
                        hover_streak = 0
                        confirmed_hover = False
                        if gap_start is None:
                            gap_start = v_t
                        else:
                            max_gap_no_usable = max(max_gap_no_usable, v_t - gap_start)

                    if snap.state == TrackingState.RELOCALIZING and last_state != TrackingState.RELOCALIZING:
                        recovery_attempts += 1
                    if (
                        last_state in (TrackingState.LOST, TrackingState.RELOCALIZING, TrackingState.DEGRADED)
                        and snap.state == TrackingState.TRACKING
                        and m.absolute_to_origin
                    ):
                        recovery_success += 1
                    last_state = snap.state

                    if snap.state == TrackingState.LOST and lost_detect_v is None:
                        lost_detect_v = v_t

            if last_usable_v is not None and (v_t - last_usable_v) >= TRACK_LOST_LAND_S:
                land_reason = f"no usable absolute measurement for {TRACK_LOST_LAND_S:.1f}s"
                land_v_t = v_t
            max_ctrl_delay = max(max_ctrl_delay, time.monotonic() - tick_start)
            next_ctrl += control_period

        # Advance virtual time to next event
        next_frame_v = (frames[frame_i][0] - t0_rec) if frame_i < len(frames) else None
        candidates = [next_ctrl]
        if next_frame_v is not None:
            candidates.append(next_frame_v)
        step = min(c for c in candidates if c > v_t + 1e-12) - v_t if any(c > v_t + 1e-12 for c in candidates) else control_period
        # Allow vision thread to run
        time.sleep(min(0.002, max(0.0005, step * 0.05)))
        v_t += max(step, 1e-4)
        if frame_i >= len(frames) and v_t > end_v:
            break

    vision.stop(0.1)
    if land_reason is None:
        land_reason = "end_of_recording"
        land_v_t = v_t

    return dict(
        mode="realtime_controller",
        origin_ok=True,
        frames=len(frames),
        control_ticks=control_ticks,
        dropped_frames=dropped,
        fresh_usable_pct=pct(fresh_usable, max(1, control_ticks)),
        absolute_localization_pct=pct(abs_avail, max(1, control_ticks)),
        relative_only_pct=pct(rel_only, max(1, control_ticks)),
        meas_age=_stats(ages),
        proc=_stats(proc),
        longest_no_usable_s=max_gap_no_usable,
        recovery_attempts=recovery_attempts,
        recovery_successes=recovery_success,
        hover_declarations=hover_decls,
        false_hover_declarations="N/A",  # no ground truth of physical hover
        time_to_tracking_loss_s=na(lost_detect_v),
        time_to_landing_decision_s=na(land_v_t),
        land_reason=land_reason,
        max_control_loop_delay_s=max_ctrl_delay,
        recovered=tracker.recovered_matches,
        soft_rekeys=tracker.soft_rekeys,
    )


def _print_row(label: str, row: Dict) -> None:
    if not row:
        print(f"  {label}: (empty)")
        return
    proc = row.get("proc") or {}
    print(
        f"  {label}: valid={row.get('raw_valid_pct', row.get('fresh_usable_pct', float('nan'))):.1f}% "
        f"abs={row.get('absolute_pct', row.get('absolute_localization_pct', float('nan')))} "
        f"recovered={row.get('recovered', 0)} "
        f"hover={row.get('hover_declarations')} false_hover={row.get('false_hover_declarations')} "
        f"proc_med={proc.get('med', float('nan')):.1f}ms "
        f"proc_p95={proc.get('p95', float('nan')):.1f}ms"
    )


def compare_flight(flight_id: str, matcher: str, mode: str) -> Dict[str, Dict]:
    frames = load_frames(flight_id)
    print(f"\n=== flight {flight_id}: {len(frames)} frames (mode={mode}) ===")
    if len(frames) < 2:
        print("  skip: not enough frames")
        return {}
    out: Dict[str, Dict] = {}
    if mode in ("perception", "both", "compare"):
        o = run_perception_original(frames, matcher)
        m = run_perception_modified(frames, matcher)
        _print_row("PERCEPTION_ORIG", o)
        _print_row("PERCEPTION_MOD", m)
        out["perception_original"] = o
        out["perception_modified"] = m
    if mode in ("realtime", "both"):
        r = run_realtime_controller(frames, matcher)
        _print_row("REALTIME", r)
        out["realtime"] = r
    return out


def _flatten(prefix: str, d: Dict) -> Dict:
    flat = {}
    for k, v in d.items():
        key = f"{prefix}_{k}" if prefix else k
        if isinstance(v, dict) and set(v) <= {"med", "p95", "mx"}:
            for sk, sv in v.items():
                flat[f"{key}_{sk}"] = sv
        else:
            flat[key] = v
    return flat


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matcher", default=DEFAULT_MATCHER)
    ap.add_argument("--flight", action="append", dest="flights")
    ap.add_argument("--compare", action="store_true", help="Run default flight set (perception)")
    ap.add_argument(
        "--mode",
        default="both",
        choices=("perception", "realtime", "both", "compare"),
        help="perception | realtime | both",
    )
    ap.add_argument(
        "--csv-out",
        default=os.path.join(HERE, "results", "20261214", "wall_hover_replay_compare.csv"),
    )
    args = ap.parse_args()
    flights = args.flights or DEFAULT_FLIGHTS
    mode = "perception" if args.compare and args.mode == "compare" else args.mode
    if args.compare and args.mode == "both":
        mode = "both"

    rows = []
    for fid in flights:
        blocks = compare_flight(fid, args.matcher, mode)
        if not blocks:
            continue
        row = dict(flight=fid)
        for name, block in blocks.items():
            row.update(_flatten(name, block))
        rows.append(row)

    if rows:
        os.makedirs(os.path.dirname(args.csv_out) or ".", exist_ok=True)
        keys = sorted({k for r in rows for k in r})
        with open(args.csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {args.csv_out}")
    print(
        "\nNote: offline metrics do not prove flight performance under different stick commands. "
        "Unmeasured metrics are N/A, never labeled as zero."
    )


if __name__ == "__main__":
    main()
