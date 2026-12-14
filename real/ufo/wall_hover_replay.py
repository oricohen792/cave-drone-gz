"""Offline replay for wall_hover — perception audit + deterministic controller core.

Modes:
  perception  — every frame through ReferenceTracker (no control)
  deterministic — virtual clock + FlightCore (same production state machine)
  both

  python wall_hover_replay.py --compare
  python wall_hover_replay.py --mode deterministic --flight 133138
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

from wall_hover_core import (
    CONTROL_PERIOD_S,
    ExternalEvents,
    FlightConfig,
    FlightCore,
    MeasEventKind,
    Phase,
)
from wall_hover_vision import (
    OriginalHardRekeyTracker,
    PoseMode,
    ReferenceTracker,
    TrackingState,
)
import wall_hover

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MATCHER = os.path.join(HERE, "wall_flow_v3.py")
RESULTS = os.path.join(HERE, "results", "20261214")
DEFAULT_FLIGHTS = ["101247", "130440", "133103", "133138", "153420"]
FRAME_RE = re.compile(r"_t(\d+\.\d+)\.jpg$")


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


def run_perception(frames, matcher) -> Dict:
    tr = ReferenceTracker(matcher)
    if len(frames) < 2:
        return {}
    t0, _, im0 = frames[0]
    base = 0.0  # virtual capture timeline = recording timestamps
    ok, n, _ = tr.lock_origin(im0, base)
    if not ok:
        return dict(origin_ok=False, origin_features=n, raw_valid_pct=0.0, absolute_pct=0.0)

    valid = abs_n = rel_n = usable_ctrl = total = 0
    proc = []
    first_abs_loss_t = None
    continuous_abs_s = 0.0
    abs_run_start = 0.0
    in_abs = True
    first_abs_relocalize_t = None
    longest_rel_only = 0.0
    rel_run = 0.0
    longest_lost = 0.0
    lost_run = 0.0
    prev_t = t0
    linked_skipped = 0

    for t, _p, im in frames[1:]:
        total += 1
        dt = t - prev_t
        prev_t = t
        snap = tr.process_frame(im, t - t0)
        mm = snap.measurement
        proc.append(mm.processing_duration_ms)
        age_ok = True  # perception has no wall-clock age
        if mm.valid:
            valid += 1
            if mm.pose_mode == PoseMode.ABSOLUTE and mm.absolute_to_origin:
                abs_n += 1
                usable_ctrl += 1
                if not in_abs:
                    if first_abs_relocalize_t is None:
                        first_abs_relocalize_t = t - t0
                    in_abs = True
                    abs_run_start = t
                continuous_abs_s = max(continuous_abs_s, t - abs_run_start if abs_run_start is not None else 0)
                rel_run = 0.0
                lost_run = 0.0
            elif mm.pose_mode == PoseMode.RELATIVE:
                rel_n += 1
                if in_abs:
                    if first_abs_loss_t is None:
                        first_abs_loss_t = t - t0
                        continuous_abs_s = max(continuous_abs_s, t - t0)
                    in_abs = False
                rel_run += dt
                longest_rel_only = max(longest_rel_only, rel_run)
                lost_run = 0.0
            else:
                lost_run += dt
                longest_lost = max(longest_lost, lost_run)
        else:
            if in_abs:
                if first_abs_loss_t is None:
                    first_abs_loss_t = t - t0
                    continuous_abs_s = max(continuous_abs_s, t - t0)
                in_abs = False
            lost_run += dt
            longest_lost = max(longest_lost, lost_run)
            # History may still have linked candidates
            linked = sum(1 for r in tr.history if r.linked_to_origin)
            if linked and snap.state in (TrackingState.LOST, TrackingState.RELOCALIZING, TrackingState.DEGRADED):
                linked_skipped += 0  # informational placeholder; core matching already prefers linked

    if in_abs:
        continuous_abs_s = max(continuous_abs_s, frames[-1][0] - t0)

    return dict(
        mode="perception",
        frames=len(frames),
        origin_ok=True,
        origin_features=n,
        raw_valid_pct=pct(valid, max(1, total)),
        absolute_pct=pct(abs_n, max(1, total)),
        relative_pct=pct(rel_n, max(1, total)),
        fresh_usable_abs_pct=pct(usable_ctrl, max(1, total)),
        proc=_stats(proc),
        first_abs_loss_s=na(first_abs_loss_t),
        continuous_abs_from_init_s=continuous_abs_s,
        first_abs_relocalize_s=na(first_abs_relocalize_t),
        longest_relative_only_s=longest_rel_only,
        longest_tracking_loss_s=longest_lost,
        soft_rekeys=tr.soft_rekeys,
        recovered_absolute=tr.recovered_matches,
        hover_declarations="N/A",
        false_hover_declarations="N/A",
    )


def run_perception_original(frames, matcher) -> Dict:
    tr = OriginalHardRekeyTracker(matcher)
    if not frames:
        return {}
    tr.lock(frames[0][2])
    synth = 0
    for _t, _p, im in frames[1:]:
        m = tr.update(im)
        if m.get("synthetic"):
            synth += 1
    return dict(
        mode="perception_original",
        raw_valid_pct=pct(tr.valid_count, max(1, tr.total)),
        hard_resets=tr.hard_resets,
        synthetic_ok_frames=synth,
        proc=_stats(tr.process_ms),
        hover_declarations="N/A",
        false_hover_declarations="N/A",
    )


def run_deterministic_controller(frames, matcher) -> Dict:
    """Virtual-clock replay using production FlightCore. No sleep(), no drone."""
    if len(frames) < 2:
        return {}

    ctrl = wall_hover.WallHoverControl(pitch_bias=0, trim=(0, 0, 0))
    cfg = FlightConfig(
        want_fly=True,
        hold_secs=30.0,
        climb_give_up=25.0,
        alt_lock_give_up_s=8.0,
        debug_roll_zero=True,
    )
    core = FlightCore(ctrl, cfg, fence_fn=wall_hover.fence)
    tracker = ReferenceTracker(matcher)

    t0_rec = frames[0][0]
    v_t = 0.0
    core.begin(v_t)
    frame_i = 0
    ages = []
    proc = []
    dropped = 0
    control_ticks = 0
    max_ctrl_delay = 0.0
    phase_time = {p.value: 0.0 for p in Phase}
    last_phase = Phase.WAITING_FOR_REFERENCE
    last_phase_t = 0.0
    # Simulated vision: process synchronously at frame arrival, deliver after proc duration
    pending_meas = None  # (ready_at_vt, snap)
    latest_snap = None
    last_consumed_id = -1

    # Seed origin at v_t=0
    ok, n, m0 = tracker.lock_origin(frames[0][2], 0.0)
    frame_i = 1
    if ok:
        from wall_hover_vision import TrackerSnapshot

        latest_snap = tracker._snap(m0)
        ev = ExternalEvents(
            new_frame=True,
            frame_capture_t=0.0,
            origin_lock_result=(True, n),
            latest_snap=latest_snap,
            worker_ok=True,
        )
        core.tick(0.0, ev)

    next_ctrl = CONTROL_PERIOD_S
    end_v = frames[-1][0] - t0_rec + 2.0

    while v_t <= end_v and core.state.reason is None:
        # Arrive frames
        while frame_i < len(frames) and (frames[frame_i][0] - t0_rec) <= v_t + 1e-9:
            cap = frames[frame_i][0] - t0_rec
            t_proc0 = time.monotonic()
            snap = tracker.process_frame(frames[frame_i][2], cap)
            proc_ms = 1000.0 * (time.monotonic() - t_proc0)
            proc.append(snap.measurement.processing_duration_ms or proc_ms)
            # Latest-frame queue: if pending not yet delivered, drop previous
            if pending_meas is not None and pending_meas[0] > v_t:
                dropped += 1
            ready = v_t + max(0.001, (snap.measurement.processing_duration_ms or proc_ms) / 1000.0)
            pending_meas = (ready, snap)
            frame_i += 1

        # Deliver vision result when ready
        new_snap = None
        if pending_meas is not None and pending_meas[0] <= v_t:
            latest_snap = pending_meas[1]
            mid = latest_snap.measurement.measurement_id
            if mid != last_consumed_id:
                new_snap = latest_snap
                last_consumed_id = mid
            pending_meas = None

        if v_t + 1e-12 >= next_ctrl:
            t_wall0 = time.monotonic()
            control_ticks += 1
            # phase duration
            if core.state.phase != last_phase:
                phase_time[last_phase.value] = phase_time.get(last_phase.value, 0) + (v_t - last_phase_t)
                last_phase = core.state.phase
                last_phase_t = v_t

            ev = ExternalEvents(
                new_snap=new_snap,
                latest_snap=latest_snap,
                worker_ok=True,
                new_frame=False,
            )
            d = core.tick(v_t, ev)
            if latest_snap is not None:
                ages.append(latest_snap.measurement.age_ms(v_t) if hasattr(latest_snap.measurement, "age_ms") else float("nan"))
                # age in virtual time: v_t - capture
                ages[-1] = 1000.0 * max(0.0, v_t - latest_snap.measurement.capture_t)
            max_ctrl_delay = max(max_ctrl_delay, time.monotonic() - t_wall0)
            next_ctrl += CONTROL_PERIOD_S
            if d.reason:
                break

        # Advance virtual time to next event (no sleep)
        candidates = [next_ctrl]
        if frame_i < len(frames):
            candidates.append(frames[frame_i][0] - t0_rec)
        if pending_meas is not None:
            candidates.append(pending_meas[0])
        future = [c for c in candidates if c > v_t + 1e-12]
        if not future:
            v_t += CONTROL_PERIOD_S
        else:
            v_t = min(future)

    phase_time[last_phase.value] = phase_time.get(last_phase.value, 0) + (v_t - last_phase_t)
    st = core.state
    return dict(
        mode="deterministic",
        frames=len(frames),
        control_ticks=control_ticks,
        dropped_frames=dropped,
        proc=_stats(proc),
        meas_age=_stats([a for a in ages if a == a]),
        max_control_loop_delay_s=max_ctrl_delay,
        t_ref=na(st.t_ref),
        t_arm_done=na(st.t_arm_done),
        t_post_arm_ok=na(st.t_post_arm_ok),
        t_climb=na(st.t_climb),
        t_alt_lock=na(st.t_alt_lock),
        t_hover=na(st.t_hover),
        t_track_loss=na(st.t_track_loss),
        t_land_decision=na(st.t_land_decision),
        termination=st.reason or "end_of_recording",
        phase_times_s=phase_time,
        hover_declarations=1 if st.confirmed_hover else 0,
        false_hover_declarations="N/A",
        absolute_localization_pct="see perception",
    )


def _print(label, row):
    if not row:
        print(f"  {label}: (empty)")
        return
    proc = row.get("proc") or {}
    print(
        f"  {label}: valid={row.get('raw_valid_pct', float('nan'))} "
        f"abs={row.get('absolute_pct', 'n/a')} "
        f"usable={row.get('fresh_usable_abs_pct', 'n/a')} "
        f"first_abs_loss={row.get('first_abs_loss_s', row.get('t_track_loss', 'n/a'))} "
        f"term={row.get('termination', '')} "
        f"proc_p95={proc.get('p95', float('nan')):.1f}ms"
    )


def _flatten(prefix, d, out=None):
    out = out or {}
    for k, v in d.items():
        key = f"{prefix}_{k}" if prefix else k
        if isinstance(v, dict) and set(v.keys()) <= {"med", "p95", "mx"}:
            for sk, sv in v.items():
                out[f"{key}_{sk}"] = sv
        elif isinstance(v, dict):
            _flatten(key, v, out)
        else:
            out[key] = v
    return out


def compare_flight(fid, matcher, mode):
    frames = load_frames(fid)
    print(f"\n=== flight {fid}: {len(frames)} frames (mode={mode}) ===")
    if len(frames) < 2:
        return {}
    out = {}
    if mode in ("perception", "both", "compare"):
        o = run_perception_original(frames, matcher)
        m = run_perception(frames, matcher)
        _print("PERCEPTION_ORIG", o)
        _print("PERCEPTION_MOD", m)
        out["perception_original"] = o
        out["perception_modified"] = m
    if mode in ("deterministic", "both"):
        d = run_deterministic_controller(frames, matcher)
        _print("DETERMINISTIC", d)
        out["deterministic"] = d
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matcher", default=DEFAULT_MATCHER)
    ap.add_argument("--flight", action="append", dest="flights")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--mode", default="both", choices=("perception", "deterministic", "both", "compare"))
    ap.add_argument("--csv-out", default=os.path.join(RESULTS, "wall_hover_replay_compare.csv"))
    args = ap.parse_args()
    flights = args.flights or DEFAULT_FLIGHTS
    mode = "perception" if args.mode == "compare" else args.mode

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
    print("\nUnmeasured metrics are N/A. Recorded video is not a physics simulator.")


if __name__ == "__main__":
    main()
