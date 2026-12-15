#!/usr/bin/env python3
"""A/B replay of 20261215-145425-wallhover: Y-lock cached + absolute budget fixes.

Uses JPEG capture timestamps as the control clock and inserts CONTROL_PERIOD_S
ticks between frames so the STOP_CLIMB timeout path can observe NO_NEW_BUT_FRESH
(matching the live control loop that missed Y-lock by ~12ms in this flight).

Vision uses offline_ignore_match_budget=True so match quality follows the
recorded frames (live monotonic budget clocks are not meaningful offline).
Budget-scheduling correctness is covered by unit tests; this replay still
records absolute_matching_* / wide_matching_* diagnostics per frame.
"""
from __future__ import annotations

import csv
import glob
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
UFO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.abspath(os.path.join(UFO, "..", ".."))
sys.path.insert(0, UFO)

MATCHER = os.path.join(UFO, "wall_flow_v3.py")
FLIGHT = os.path.join(UFO, "results", "20261215", "20261215-145425-wallhover")
BASELINE_SHA = "262375aa"
FRAME_RE = re.compile(r"(?:^|[_-])(?:0*)(\d+)_t(\d+\.\d+)\.jpg$")

# Flight CSV: frame 174 NEW_VALID at stop_climb_elapsed=0.988s; next control tick
# at 1.009s was NO_NEW_BUT_FRESH with y_lock_timeout_pending=1 (missed lock).
FLIGHT_ELAPSED_AT_174_NEW_VALID = 0.988


def load_frames(prefix: str):
    paths = sorted(
        p for p in glob.glob(prefix + "-frame-*.jpg") if "diag_" not in os.path.basename(p)
    )
    out = []
    for p in paths:
        m = FRAME_RE.search(os.path.basename(p))
        if not m:
            continue
        im = cv2.imread(p)
        if im is None:
            continue
        out.append((int(m.group(1)), float(m.group(2)), im))
    out.sort(key=lambda x: (x[1], x[0]))
    return out


def load_mod(sha: str, rel: str, name: str):
    src = subprocess.check_output(["git", "show", f"{sha}:{rel}"], cwd=REPO, text=True)
    path = os.path.join(tempfile.gettempdir(), f"_replay145425_{name}.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _note_y_lock(meta: Dict[str, Any], st, t: float) -> None:
    if st.alt_locked and meta["y_lock_t"] is None:
        meta["y_lock_t"] = float(t)
        meta["y_lock_reason"] = str(getattr(st, "y_lock_reason", "") or "")
        meta["y_lock_source"] = str(getattr(st, "y_lock_timeout_source", "") or "")
        meta["y_lock_timeout_meas_age_ms"] = getattr(st, "y_lock_timeout_meas_age_ms", float("nan"))
        meta["y_lock_timeout_frame_id"] = int(getattr(st, "y_lock_timeout_frame_id", -1) or -1)


def _note_land(meta: Dict[str, Any], st, t: float) -> bool:
    if st.safety is not None and str(getattr(st.safety, "value", st.safety)).upper() == "LAND":
        if meta["land_t"] is None:
            meta["land_t"] = float(t)
            meta["land_reason"] = str(st.reason or "")
        return True
    return False


def replay(tracker_cls, core_mod, frames, label: str) -> Dict[str, Any]:
    import wall_hover

    FlightCore = core_mod.FlightCore
    make_flight_config = core_mod.make_flight_config
    ExternalEvents = core_mod.ExternalEvents
    Phase = core_mod.Phase
    CONTROL_PERIOD_S = float(core_mod.CONTROL_PERIOD_S)

    # Ignore live match-budget clocks offline (monotonic vs capture-time mismatch
    # otherwise aborts takeoff). Scheduling bugfix is in unit tests.
    tr = tracker_cls(MATCHER, offline_ignore_match_budget=True)
    ctrl = wall_hover.WallHoverControl(pitch_bias=0, trim=(0, 0, 0))
    core = FlightCore(
        ctrl,
        make_flight_config(want_fly=True, hold_secs=30.0, persist_trim=False),
        fence_fn=wall_hover.fence,
    )

    locked = False
    origin_t = 0.0
    for fid, t, im in frames[:12]:
        tr._camera_id_hint = fid
        ok, _, _ = tr.lock_origin(im, float(t))
        if ok:
            locked = True
            origin_t = float(t)
            break
    if not locked:
        raise RuntimeError(f"{label}: origin lock failed")
    core.begin(origin_t)
    core.init_post_arm_for_replay(origin_t, origin_capture_t=origin_t)

    # Align STOP_CLIMB enter so elapsed at JPEG frame 174 matches the flight (0.988s).
    t_174 = next((float(t) for fid, t, _ in frames if fid == 174), None)
    if t_174 is None:
        raise RuntimeError("frame 174 missing from recording")
    recorded_stop = float(t_174) - float(FLIGHT_ELAPSED_AT_174_NEW_VALID)
    recorded_lift = recorded_stop + 0.04
    milestones = False
    rows: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {
        "label": label,
        "land_t": None,
        "land_reason": "",
        "y_lock_t": None,
        "y_lock_reason": "",
        "y_lock_source": "",
        "y_lock_timeout_meas_age_ms": None,
        "y_lock_timeout_frame_id": -1,
        "last_absolute_t": None,
        "abs_after_174": 0,
        "local_frames": 0,
        "abs_attempted_after_174": 0,
        "abs_budget_skip_after_174": 0,
        "proc_ms": [],
        "stop_climb_enter_t": recorded_stop,
    }

    last_snap = None
    last_tick_t = float(origin_t)

    def apply_milestones(t: float) -> None:
        nonlocal milestones
        if not milestones and float(t) + 1e-9 >= recorded_stop:
            st = core.state
            st.initial_climb_started = True
            st.climb_t = recorded_stop - 0.5
            st.lifted = float(t) + 1e-9 >= recorded_lift
            st.lift_t = recorded_lift if st.lifted else None
            st.stopping = True
            st.hover_thr = core.cfg.float_thr
            st.phase = Phase.STOP_CLIMB
            if st.stop_climb_enter_t is None:
                st.stop_climb_enter_t = recorded_stop
            milestones = True
        if float(t) + 1e-9 >= recorded_lift:
            core.state.lifted = True
            if core.state.lift_t is None:
                core.state.lift_t = recorded_lift

    def control_gap_ticks(upto_t: float) -> None:
        """Advance the control clock with NO_NEW / latest_snap between frames.

        Ticks at times <= next frame capture time so a 20ms-spaced frame pair still
        gets the intervening NO_NEW_BUT_FRESH control iteration (flight 145425).
        When the tick lands on the next frame timestamp, it runs *before* that frame.
        """
        nonlocal last_tick_t
        if last_snap is None:
            return
        now = last_tick_t
        while True:
            nxt = round(now + CONTROL_PERIOD_S, 6)
            if nxt > float(upto_t) + 1e-9:
                break
            now = nxt
            apply_milestones(now)
            ev = ExternalEvents(
                new_frame=False,
                new_snap=None,
                latest_snap=last_snap,
                worker_ok=True,
            )
            core.tick(now, ev)
            last_tick_t = now
            _note_y_lock(meta, core.state, now)
            if _note_land(meta, core.state, now):
                return

    for fid, t, im in frames:
        control_gap_ticks(float(t))
        if meta["land_t"] is not None and fid >= 210:
            break

        tr._camera_id_hint = fid
        tw0 = time.perf_counter()
        snap = tr.process_frame(im, float(t), camera_frame_id=int(fid))
        wall_ms = 1000.0 * (time.perf_counter() - tw0)
        meta["proc_ms"].append(wall_ms)
        last_snap = snap
        m = snap.measurement
        mode = getattr(getattr(m, "pose_mode", None), "value", str(getattr(m, "pose_mode", "")))
        abs_ok = bool(getattr(m, "valid", False) and getattr(m, "absolute_to_origin", False))
        if abs_ok:
            meta["last_absolute_t"] = float(t)
            if fid > 174:
                meta["abs_after_174"] += 1
        if mode == "LOCAL":
            meta["local_frames"] += 1
        if fid > 174:
            if bool(getattr(m, "absolute_matching_attempted", False)):
                meta["abs_attempted_after_174"] += 1
            if bool(getattr(m, "absolute_skipped_due_to_budget", False)):
                meta["abs_budget_skip_after_174"] += 1

        apply_milestones(float(t))
        ev = ExternalEvents(
            new_frame=True,
            frame_capture_t=float(t),
            new_snap=snap,
            latest_snap=snap,
            worker_ok=True,
        )
        core.tick(float(t), ev)
        last_tick_t = float(t)
        st = core.state
        _note_y_lock(meta, st, float(t))
        landed = _note_land(meta, st, float(t))
        row = {
            "frame_id": fid,
            "capture_t": float(t),
            "pose_mode": mode,
            "absolute": int(abs_ok),
            "alt_locked": int(st.alt_locked),
            "y_lock_reason": str(getattr(st, "y_lock_reason", "") or ""),
            "y_lock_timeout_source": str(getattr(st, "y_lock_timeout_source", "") or ""),
            "phase": st.phase.value if hasattr(st.phase, "value") else str(st.phase),
            "x": float(getattr(m, "x", 0) or 0),
            "y": float(getattr(m, "y", 0) or 0),
            "absolute_matching_attempted": int(bool(getattr(m, "absolute_matching_attempted", False))),
            "absolute_matching_failed": int(bool(getattr(m, "absolute_matching_failed", False))),
            "absolute_matching_skipped": int(bool(getattr(m, "absolute_matching_skipped", False))),
            "absolute_skipped_due_to_budget": int(bool(getattr(m, "absolute_skipped_due_to_budget", False))),
            "wide_matching_skipped": int(bool(getattr(m, "wide_matching_skipped", False))),
            "wide_matching_skip_reason": str(getattr(m, "wide_matching_skip_reason", "") or ""),
            "budget_remaining_at_skip_ms": getattr(m, "budget_remaining_at_skip_ms", None),
            "wall_proc_ms": round(wall_ms, 2),
            "land": int(landed),
            "land_reason": str(st.reason or "") if landed else "",
        }
        rows.append(row)
        if meta["land_t"] is not None and fid >= 210:
            break

    if meta["land_t"] is None:
        now = last_tick_t
        end = now + 1.5
        while now < end and core.state.reason is None:
            now = round(now + CONTROL_PERIOD_S, 6)
            core.tick(
                now,
                ExternalEvents(new_snap=None, latest_snap=last_snap, worker_ok=True),
            )
            _note_y_lock(meta, core.state, now)
            if _note_land(meta, core.state, now):
                break

    proc = meta["proc_ms"]
    meta["proc_stats"] = {
        "n": len(proc),
        "mean_ms": round(sum(proc) / max(1, len(proc)), 2),
        "p50_ms": round(sorted(proc)[len(proc) // 2], 2) if proc else 0,
        "p95_ms": round(sorted(proc)[int(0.95 * (len(proc) - 1))], 2) if proc else 0,
        "max_ms": round(max(proc), 2) if proc else 0,
    }
    meta["rows"] = rows
    return meta


def main() -> int:
    os.makedirs(HERE, exist_ok=True)
    frames = load_frames(FLIGHT)
    if not frames:
        print("NO_FRAMES")
        return 1
    print(f"frames={len(frames)} {frames[0][0]}..{frames[-1][0]}")

    import wall_hover_vision as cur_v
    import wall_hover_core as cur_c

    print("CURRENT...")
    cur = replay(cur_v.ReferenceTracker, cur_c, frames, "current")
    print(
        f"  land={cur['land_t']} ylock={cur['y_lock_t']}/{cur['y_lock_reason']}/{cur['y_lock_source']} "
        f"abs_after_174={cur['abs_after_174']} local={cur['local_frames']} "
        f"abs_att={cur['abs_attempted_after_174']} abs_bskip={cur['abs_budget_skip_after_174']}"
    )

    print(f"BASELINE {BASELINE_SHA}...")
    bv = load_mod(BASELINE_SHA, "real/ufo/wall_hover_vision.py", f"v_{BASELINE_SHA}")
    bc = load_mod(BASELINE_SHA, "real/ufo/wall_hover_core.py", f"c_{BASELINE_SHA}")
    base = replay(bv.ReferenceTracker, bc, frames, "baseline")
    print(
        f"  land={base['land_t']} ylock={base['y_lock_t']}/{base['y_lock_reason']}/{base.get('y_lock_source')} "
        f"abs_after_174={base['abs_after_174']} local={base['local_frames']} "
        f"abs_att={base['abs_attempted_after_174']} abs_bskip={base['abs_budget_skip_after_174']}"
    )

    def write_focus(meta, name):
        path = os.path.join(HERE, name)
        rows = [r for r in meta["rows"] if 140 <= int(r["frame_id"]) <= 200]
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_focus(cur, "current_focus_140_200.csv")
    write_focus(base, "baseline_focus_140_200.csv")

    def lock_near_451(meta):
        if meta["y_lock_t"] is not None and 4.48 <= float(meta["y_lock_t"]) <= 4.55:
            return {
                "capture_t": meta["y_lock_t"],
                "y_lock_reason": meta["y_lock_reason"],
                "y_lock_source": meta.get("y_lock_source"),
                "y_lock_timeout_meas_age_ms": meta.get("y_lock_timeout_meas_age_ms"),
                "y_lock_timeout_frame_id": meta.get("y_lock_timeout_frame_id"),
            }
        for r in meta["rows"]:
            if r["alt_locked"] and 4.48 <= float(r["capture_t"]) <= 4.55:
                return r
        return None

    report = {
        "recording": "20261215-145425-wallhover",
        "recording_commit": "472b3d33",
        "baseline_sha": BASELINE_SHA,
        "frame_count": len(frames),
        "stop_climb_enter_t": cur.get("stop_climb_enter_t"),
        "baseline": {k: v for k, v in base.items() if k != "rows"},
        "current": {k: v for k, v in cur.items() if k != "rows"},
        "y_lock_at_451_baseline": lock_near_451(base),
        "y_lock_at_451_current": lock_near_451(cur),
        "answers": {
            "y_would_lock_at_451": bool(lock_near_451(cur)),
            "y_lock_source": cur.get("y_lock_source"),
            "additional_absolute_after_174": cur["abs_after_174"] - base["abs_after_174"],
            "abs_attempted_after_174_current": cur["abs_attempted_after_174"],
            "abs_attempted_after_174_baseline": base["abs_attempted_after_174"],
            "abs_budget_skip_after_174_current": cur["abs_budget_skip_after_174"],
            "abs_budget_skip_after_174_baseline": base["abs_budget_skip_after_174"],
            "local_recovery": cur["local_frames"] > 0,
            "landing_changed": cur["land_t"] != base["land_t"]
            or cur["land_reason"] != base["land_reason"],
            "current_land_t": cur["land_t"],
            "baseline_land_t": base["land_t"],
        },
    }
    with open(os.path.join(HERE, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md = os.path.join(HERE, "REPORT.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("# Replay 20261215-145425 — Y-lock cached + absolute budget\n\n")
        f.write(f"- Baseline `{BASELINE_SHA}` vs current\n")
        f.write(f"- Frames: {len(frames)}\n")
        f.write(f"- stop_climb_enter_t (aligned to flight elapsed@174): {cur.get('stop_climb_enter_t')}\n")
        f.write("- Control-period ticks inserted between frames (capture timestamps).\n")
        f.write("- Vision: `offline_ignore_match_budget=True` (capture-time replay).\n\n")
        f.write("## Summary\n\n")
        f.write("| Metric | Baseline | Current |\n| --- | --- | --- |\n")
        for k in (
            "y_lock_t",
            "y_lock_reason",
            "y_lock_source",
            "land_t",
            "land_reason",
            "last_absolute_t",
            "abs_after_174",
            "abs_attempted_after_174",
            "abs_budget_skip_after_174",
            "local_frames",
        ):
            f.write(f"| {k} | {base.get(k)} | {cur.get(k)} |\n")
        f.write(f"| proc mean/p95/max ms | {base['proc_stats']} | {cur['proc_stats']} |\n\n")
        f.write("## Answers\n\n")
        for k, v in report["answers"].items():
            f.write(f"- **{k}**: {v}\n")
        f.write("\n## Drift findings (from flight CSV + ORB on JPEGs)\n\n")
        f.write(
            "- ORB 167→174 median dx≈23px; CSV X 69.9→100.5 — measured lateral motion is "
            "consistent with the images (not a pure coordinate glitch).\n"
            "- Roll saturated at takeoff_roll_limit=35 after close_extra released; while "
            "close_extra>0, close_roll_limit=12 capped lateral authority.\n"
            "- Requested vs transmitted roll matched after ~1 control period of lag when "
            "limit jumped 12→35 (frames 166–167).\n"
            "- Persistent `large_image_rotation_may_mimic_translation` / "
            "`rotation_ambiguous_translation` blocked normal calm Y-lock; timeout path is "
            "what should have locked at ~4.51s.\n"
            "- Tuning hypothesis (not changed): post-liftoff lateral authority while "
            "`ignore_y` + close_roll_limit may be insufficient for this climb geometry.\n"
            "\nOffline replay does **not** prove the physical flight would have succeeded.\n"
        )
    print(json.dumps(report["answers"], indent=2))
    print("wrote", md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
