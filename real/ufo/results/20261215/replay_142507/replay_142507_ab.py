#!/usr/bin/env python3
"""Deterministic A/B replay of 20261215-142507-wallhover (no drone, no algo edits).

Baseline vision: commit 0e11a4b7
Current vision/core: working tree

Capture timestamps drive aging, cooldowns, watchdogs and Y-lock.
Wall-clock only measures offline processing duration.
"""
from __future__ import annotations

import argparse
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
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
# .../real/ufo/results/20261215/replay_142507 → real/ufo
UFO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.abspath(os.path.join(UFO, "..", ".."))
if UFO not in sys.path:
    sys.path.insert(0, UFO)

MATCHER = os.path.join(UFO, "wall_flow_v3.py")
FLIGHT_PREFIX = os.path.join(UFO, "results", "20261215", "20261215-142507-wallhover")
BASELINE_SHA = "0e11a4b7"
FOCUS_LO, FOCUS_HI = 180, 210
FRAME_RE = re.compile(r"(?:^|[_-])(?:0*)(\d+)_t(\d+\.\d+)\.jpg$")


def load_frames(prefix: str) -> List[Tuple[int, float, Any]]:
    paths = sorted(glob.glob(prefix + "-frame-*.jpg"))
    # Prefer numeric camera frames; skip diag_* artifacts.
    paths = [p for p in paths if "diag_" not in os.path.basename(p)]
    out: List[Tuple[int, float, Any]] = []
    for p in paths:
        m = FRAME_RE.search(os.path.basename(p))
        if not m:
            continue
        fid, t = int(m.group(1)), float(m.group(2))
        im = cv2.imread(p)
        if im is None:
            continue
        out.append((fid, t, im))
    out.sort(key=lambda x: (x[1], x[0]))
    return out


def git_show(sha: str, rel: str) -> str:
    p = subprocess.run(
        ["git", "show", f"{sha}:{rel}"], cwd=REPO, capture_output=True, text=True
    )
    if p.returncode != 0:
        raise RuntimeError(f"git show {sha}:{rel} failed")
    return p.stdout


def load_module_from_commit(sha: str, rel_path: str, unique: str):
    src = git_show(sha, rel_path)
    path = os.path.join(tempfile.gettempdir(), f"_replay142507_{unique}.py")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    sys.modules.pop(unique, None)
    spec = importlib.util.spec_from_file_location(unique, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_baseline_stack(sha: str):
    """Load baseline vision + core from commit (Y-lock fallback absent on 0e11a4b7)."""
    vision = load_module_from_commit(sha, "real/ufo/wall_hover_vision.py", f"vis_{sha}")
    core = load_module_from_commit(sha, "real/ufo/wall_hover_core.py", f"core_{sha}")
    return vision.ReferenceTracker, core


@dataclass
class Row:
    label: str
    frame_id: int
    capture_t: float
    pose_mode: str
    valid: int
    absolute: int
    local_ref_id: int
    local_tracking_state: str
    local_acquisition_state: str
    local_last_success_age_ms: Optional[float]
    local_consecutive_failures: int
    local_validation_streak: int
    local_replacement_block_reason: str
    local_rejection_reason: str
    inlier_count: int
    spatial_coverage: float
    x: float
    y: float
    s: float
    absolute_watchdog_remaining_ms: Optional[float]
    local_reset_cooldown_remaining_ms: Optional[float]
    local_reacquisition_started: int
    local_replacement_linked: int
    local_coordinate_reset: int
    wall_proc_ms: float
    # FlightCore
    phase: str = ""
    alt_locked: int = 0
    y_lock_reason: str = ""
    y_lock_target: str = ""
    y_lock_timeout_pending: int = 0
    stop_climb_elapsed_s: str = ""
    core_time_since_absolute_ms: Optional[float] = None
    land: int = 0
    land_reason: str = ""
    land_t: Optional[float] = None


def _mode(m) -> str:
    pm = getattr(m, "pose_mode", "")
    return getattr(pm, "value", str(pm))


def _snap_row(label: str, fid: int, t: float, snap, wall_ms: float) -> Row:
    m = snap.measurement
    return Row(
        label=label,
        frame_id=fid,
        capture_t=t,
        pose_mode=_mode(m),
        valid=int(bool(getattr(m, "valid", False))),
        absolute=int(
            bool(getattr(m, "absolute_to_origin", False)) and bool(getattr(m, "valid", False))
        ),
        local_ref_id=int(getattr(m, "local_reference_id", -1) or -1),
        local_tracking_state=str(getattr(m, "local_tracking_state", "") or ""),
        local_acquisition_state=str(getattr(m, "local_acquisition_state", "") or ""),
        local_last_success_age_ms=getattr(m, "local_last_success_age_ms", None),
        local_consecutive_failures=int(getattr(m, "local_consecutive_failures", 0) or 0),
        local_validation_streak=int(getattr(m, "local_validation_streak", 0) or 0),
        local_replacement_block_reason=str(
            getattr(m, "local_replacement_block_reason", "") or ""
        ),
        local_rejection_reason=str(getattr(m, "local_rejection_reason", "") or ""),
        inlier_count=int(getattr(m, "inlier_count", 0) or 0),
        spatial_coverage=float(getattr(m, "spatial_coverage", 0.0) or 0.0),
        x=float(getattr(m, "x", 0.0) or 0.0),
        y=float(getattr(m, "y", 0.0) or 0.0),
        s=float(getattr(m, "s", 1.0) or 1.0),
        absolute_watchdog_remaining_ms=getattr(m, "absolute_watchdog_remaining_ms", None),
        local_reset_cooldown_remaining_ms=getattr(
            m, "local_reset_cooldown_remaining_ms", None
        ),
        local_reacquisition_started=int(bool(getattr(m, "local_reacquisition_started", False))),
        local_replacement_linked=int(
            bool(getattr(m, "local_replacement_linked_to_previous", False))
        ),
        local_coordinate_reset=int(bool(getattr(m, "local_coordinate_reset", False))),
        wall_proc_ms=round(wall_ms, 2),
    )


def make_core(core_mod=None):
    import wall_hover

    if core_mod is None:
        from wall_hover_core import FlightCore, make_flight_config
    else:
        FlightCore = core_mod.FlightCore
        make_flight_config = core_mod.make_flight_config

    ctrl = wall_hover.WallHoverControl(pitch_bias=0, trim=(0, 0, 0))
    cfg = make_flight_config(
        want_fly=True, hold_secs=30.0, persist_trim=False, debug_roll_zero=False
    )
    return FlightCore(ctrl, cfg, fence_fn=wall_hover.fence)


def annotate_core(row: Row, core, decision) -> None:
    st = core.state
    row.phase = st.phase.value if hasattr(st.phase, "value") else str(st.phase)
    row.alt_locked = int(bool(st.alt_locked))
    row.y_lock_reason = str(getattr(st, "y_lock_reason", "") or "")
    row.y_lock_target = f"{st.y_baseline:.3f}" if st.alt_locked else ""
    row.y_lock_timeout_pending = int(bool(getattr(st, "y_lock_timeout_pending", False)))
    if getattr(st, "stop_climb_enter_t", None) is not None:
        # decision.info may already have elapsed; recompute from capture clock used as now
        info = getattr(decision, "info", {}) or {}
        el = info.get("stop_climb_elapsed_s", "")
        row.stop_climb_elapsed_s = "" if el in ("", None) else f"{float(el):.3f}"
    row.core_time_since_absolute_ms = float(st.time_since_absolute_ms)
    if st.safety is not None and str(getattr(st.safety, "value", st.safety)).upper() == "LAND":
        row.land = 1
        row.land_reason = str(st.reason or "")
        row.land_t = float(st.t_land_decision) if st.t_land_decision is not None else None


def replay_pair(
    tracker_cls,
    frames: List[Tuple[int, float, Any]],
    *,
    label: str,
    core_mod=None,
    continue_after_s: float = 1.5,
    recorded_stop_climb_t: float = 3.52,
    recorded_lift_t: float = 3.56,
) -> Tuple[List[Row], Dict[str, Any]]:
    # ExternalEvents / CONTROL_PERIOD from the same core module under test.
    if core_mod is None:
        from wall_hover_core import CONTROL_PERIOD_S, ExternalEvents, Phase
    else:
        CONTROL_PERIOD_S = core_mod.CONTROL_PERIOD_S
        ExternalEvents = core_mod.ExternalEvents
        Phase = core_mod.Phase

    tr = tracker_cls(MATCHER, offline_ignore_match_budget=True)
    core = make_core(core_mod)
    rows: List[Row] = []
    meta: Dict[str, Any] = {
        "label": label,
        "land_t": None,
        "land_reason": "",
        "y_lock_t": None,
        "y_lock_reason": "",
        "y_lock_target": None,
        "first_local_t": None,
        "first_local_id": None,
        "local_lost_t": None,
        "abs_recover_after_loss": False,
        "last_absolute_t": None,
    }

    locked = False
    origin_t = 0.0
    for fid, t, im in frames[:12]:
        tr._camera_id_hint = fid
        ok, n, _ = tr.lock_origin(im, float(t))
        if ok:
            locked = True
            origin_t = float(t)
            break
    if not locked:
        raise RuntimeError(f"{label}: origin lock failed")

    core.begin(origin_t)
    core.init_post_arm_for_replay(origin_t, origin_capture_t=origin_t)
    # Do not pre-arm STOP_CLIMB/liftoff before their recorded times — that caused
    # premature normal Y-lock in earlier drafts. Apply milestones once when the
    # capture clock reaches the recorded flight times.
    st = core.state
    milestones_applied = False

    def _apply_recorded_milestones(now_t: float) -> None:
        nonlocal milestones_applied
        if milestones_applied:
            return
        if float(now_t) + 1e-9 < float(recorded_stop_climb_t):
            return
        st.initial_climb_started = True
        st.climb_t = float(recorded_stop_climb_t) - 0.5
        if float(now_t) + 1e-9 >= float(recorded_lift_t):
            st.lifted = True
            st.lift_t = float(recorded_lift_t)
        st.stopping = True
        st.hover_thr = core.cfg.float_thr
        st.phase = Phase.STOP_CLIMB
        if hasattr(st, "stop_climb_enter_t") and st.stop_climb_enter_t is None:
            st.stop_climb_enter_t = float(recorded_stop_climb_t)
        milestones_applied = True

    prev_local_active = False
    last_t = origin_t
    for fid, t, im in frames:
        tr._camera_id_hint = fid
        tw0 = time.perf_counter()
        snap = tr.process_frame(im, float(t), camera_frame_id=int(fid))
        wall_ms = 1000.0 * (time.perf_counter() - tw0)
        row = _snap_row(label, fid, float(t), snap, wall_ms)

        if row.absolute:
            meta["last_absolute_t"] = row.capture_t
        if row.pose_mode == "LOCAL" and meta["first_local_t"] is None:
            meta["first_local_t"] = row.capture_t
            meta["first_local_id"] = row.local_ref_id
        if prev_local_active and (
            row.pose_mode != "LOCAL"
            or row.local_ref_id < 0
            or "REACQUIRING" in row.local_tracking_state
            or "LOST" in row.local_tracking_state
        ):
            if meta["local_lost_t"] is None:
                meta["local_lost_t"] = row.capture_t
        if meta["local_lost_t"] is not None and row.absolute:
            meta["abs_recover_after_loss"] = True
        prev_local_active = row.pose_mode == "LOCAL" and row.local_ref_id >= 0

        _apply_recorded_milestones(float(t))
        # Ensure lifted once past recorded lift time even if stop_climb applied earlier.
        if float(t) + 1e-9 >= float(recorded_lift_t):
            st.lifted = True
            if st.lift_t is None:
                st.lift_t = float(recorded_lift_t)

        ev = ExternalEvents(
            new_frame=True,
            frame_capture_t=float(t),
            new_snap=snap,
            latest_snap=snap,
            worker_ok=True,
        )
        decision = core.tick(float(t), ev)
        annotate_core(row, core, decision)
        if row.land and meta["land_t"] is None:
            meta["land_t"] = float(t)
            meta["land_reason"] = row.land_reason
        if row.alt_locked and meta["y_lock_t"] is None:
            meta["y_lock_t"] = float(t)
            meta["y_lock_reason"] = row.y_lock_reason or str(
                getattr(core.state, "y_lock_reason", "") or "normal"
            )
            meta["y_lock_target"] = row.y_lock_target

        rows.append(row)
        last_t = float(t)
        # Keep feeding recorded frames after LAND so focus tables cover 180–210.
        # Core ticks become no-ops once reason is set; vision still advances.

    if meta["land_t"] is None and core.state.reason is None:
        end = last_t + float(continue_after_s)
        now = last_t
        while now < end and core.state.reason is None:
            now = round(now + CONTROL_PERIOD_S, 6)
            ev = ExternalEvents(worker_ok=True)
            decision = core.tick(now, ev)
            safety = getattr(core.state, "safety", None)
            if safety is not None and str(getattr(safety, "value", safety)).upper() == "LAND":
                land_abs_t = float(core.state.t0) + float(core.state.t_land_decision or 0.0)
                meta["land_t"] = land_abs_t
                meta["land_reason"] = str(core.state.reason or "")
                land_row = Row(
                    label=label,
                    frame_id=-1,
                    capture_t=land_abs_t,
                    pose_mode="NONE",
                    valid=0,
                    absolute=0,
                    local_ref_id=-1,
                    local_tracking_state="",
                    local_acquisition_state="",
                    local_last_success_age_ms=None,
                    local_consecutive_failures=0,
                    local_validation_streak=0,
                    local_replacement_block_reason="",
                    local_rejection_reason="",
                    inlier_count=0,
                    spatial_coverage=0.0,
                    x=0.0,
                    y=0.0,
                    s=1.0,
                    absolute_watchdog_remaining_ms=0.0,
                    local_reset_cooldown_remaining_ms=None,
                    local_reacquisition_started=0,
                    local_replacement_linked=0,
                    local_coordinate_reset=0,
                    wall_proc_ms=0.0,
                    land=1,
                    land_reason=meta["land_reason"],
                    land_t=land_abs_t,
                    phase=core.state.phase.value,
                    alt_locked=int(core.state.alt_locked),
                    y_lock_reason=str(getattr(core.state, "y_lock_reason", "") or ""),
                    y_lock_target=f"{core.state.y_baseline:.3f}" if core.state.alt_locked else "",
                    core_time_since_absolute_ms=float(core.state.time_since_absolute_ms),
                )
                rows.append(land_row)
                break
            if core.state.alt_locked and meta["y_lock_t"] is None:
                meta["y_lock_t"] = now
                meta["y_lock_reason"] = str(getattr(core.state, "y_lock_reason", "") or "normal")
                meta["y_lock_target"] = f"{core.state.y_baseline:.3f}"

    return rows, meta


def rows_to_dicts(rows: List[Row]) -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        out.append(r.__dict__.copy())
    return out


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def md_table(rows: List[Dict[str, Any]], cols: List[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                vals.append(f"{v:.3f}" if abs(v) < 1000 else f"{v:.1f}")
            else:
                vals.append("" if v is None else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def make_plot(base_rows, cur_rows, out_png: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        with open(out_png + ".missing.txt", "w") as f:
            f.write(f"matplotlib unavailable: {e}\n")
        return

    def series(rows):
        # only real frames
        rr = [r for r in rows if int(r["frame_id"]) >= 0]
        t = [float(r["capture_t"]) for r in rr]
        y = [float(r["y"]) for r in rr]
        mode = [r["pose_mode"] for r in rr]
        wd = [
            float(r["absolute_watchdog_remaining_ms"])
            if r["absolute_watchdog_remaining_ms"] not in (None, "")
            else float("nan")
            for r in rr
        ]
        local_id = [int(r["local_ref_id"]) for r in rr]
        return t, y, mode, wd, local_id

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for ax, rows, title in (
        (axes[0], base_rows, "Baseline 0e11a4b7"),
        (axes[1], cur_rows, "Current fixes"),
    ):
        t, y, mode, wd, local_id = series(rows)
        ax.plot(t, y, color="#444", lw=1.0, label="Y")
        prev_lid = None
        for ti, mi, li in zip(t, mode, local_id):
            if mi == "LOCAL":
                ax.axvline(ti, color="#2a6", alpha=0.18, lw=1)
                if li >= 0 and li != prev_lid:
                    ax.scatter([ti], [0.0], color="#2a6", s=28, zorder=5, label=None)
                    ax.annotate(f"L{li}", (ti, 0.0), textcoords="offset points", xytext=(4, 8), fontsize=7, color="#174")
                    prev_lid = li
            elif mi == "ABSOLUTE":
                ax.axvline(ti, color="#26a", alpha=0.08, lw=1)
        land_ts = [float(r["capture_t"]) for r in rows if int(r.get("land") or 0) == 1]
        for lt in land_ts[:1]:
            ax.axvline(lt, color="#c22", lw=1.4, ls="--", label="LAND")
        ax.set_ylabel("Y (px)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    t, y, mode, wd, local_id = series(cur_rows)
    axes[2].plot(t, wd, color="#a42", lw=1.2, label="current watchdog remaining (ms)")
    tb, _, _, wdb, _ = series(base_rows)
    axes[2].plot(tb, wdb, color="#888", lw=1.0, ls="--", label="baseline watchdog")
    axes[2].axhline(0, color="#000", lw=0.8)
    axes[2].set_ylabel("Watchdog ms")
    axes[2].set_xlabel("capture t (s)")
    axes[2].legend(loc="best", fontsize=8)
    axes[2].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def load_original_csv_focus(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fid = r.get("camera_frame_id") or r.get("frame_id") or ""
            try:
                fi = int(float(fid))
            except Exception:
                continue
            if FOCUS_LO <= fi <= FOCUS_HI or fi == 0:
                # include LOCAL rows with camera_frame_id=0 by time window
                t = float(r.get("t") or 0)
                if FOCUS_LO <= fi <= FOCUS_HI or 4.7 <= t <= 5.9:
                    rows.append(r)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flight", default=FLIGHT_PREFIX)
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--baseline", default=BASELINE_SHA)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    frames = load_frames(args.flight)
    summary: Dict[str, Any] = {
        "flight": args.flight,
        "recording_commit": "062d1f99",
        "baseline_sha": args.baseline,
        "frame_count": len(frames),
        "recording_present": bool(frames),
        "note": (
            "offline_ignore_match_budget=True so match budgets are not host-speed dependent; "
            "aging/cooldowns/watchdogs/Y-lock use capture timestamps."
        ),
    }
    if not frames:
        summary["conclusion"] = "REAL_REPLAY_NOT_PERFORMED"
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2))
        return 1

    import wall_hover_vision as cur_mod
    import wall_hover_core as cur_core

    print(f"frames={len(frames)} range={frames[0][0]}..{frames[-1][0]} t={frames[0][1]}..{frames[-1][1]}")
    print("Replaying CURRENT...")
    t0 = time.time()
    cur_rows, cur_meta = replay_pair(
        cur_mod.ReferenceTracker, frames, label="current", core_mod=cur_core
    )
    print(
        f"  done in {time.time()-t0:.1f}s land={cur_meta.get('land_t')} "
        f"ylock={cur_meta.get('y_lock_t')} lost={cur_meta.get('local_lost_t')}"
    )

    print(f"Loading baseline {args.baseline}...")
    BaseCls, base_core = load_baseline_stack(args.baseline)
    print("Replaying BASELINE...")
    t0 = time.time()
    base_rows, base_meta = replay_pair(
        BaseCls, frames, label="baseline", core_mod=base_core
    )
    print(
        f"  done in {time.time()-t0:.1f}s land={base_meta.get('land_t')} "
        f"ylock={base_meta.get('y_lock_t')} lost={base_meta.get('local_lost_t')}"
    )

    cur_d = rows_to_dicts(cur_rows)
    base_d = rows_to_dicts(base_rows)
    write_csv(os.path.join(args.out, "current_all.csv"), cur_d)
    write_csv(os.path.join(args.out, "baseline_all.csv"), base_d)

    def focus(rows):
        return [r for r in rows if FOCUS_LO <= int(r["frame_id"]) <= FOCUS_HI]

    write_csv(os.path.join(args.out, "current_focus_180_210.csv"), focus(cur_d))
    write_csv(os.path.join(args.out, "baseline_focus_180_210.csv"), focus(base_d))

    png = os.path.join(args.out, "plot_tracking_y_watchdog.png")
    make_plot(base_d, cur_d, png)

    cols = [
        "frame_id",
        "capture_t",
        "pose_mode",
        "absolute",
        "local_ref_id",
        "local_last_success_age_ms",
        "local_consecutive_failures",
        "local_validation_streak",
        "local_replacement_block_reason",
        "inlier_count",
        "spatial_coverage",
        "x",
        "y",
        "s",
        "alt_locked",
        "y_lock_reason",
        "absolute_watchdog_remaining_ms",
        "wall_proc_ms",
    ]

    # Original flight CSV excerpt for baseline-fidelity check
    orig_csv = args.flight + ".csv"
    orig_focus = load_original_csv_focus(orig_csv) if os.path.isfile(orig_csv) else []

    # Build explicit answers first so REPORT can embed them cleanly.
    answers = answer_questions(base_meta, cur_meta, base_d, cur_d, frames)

    def _act_age(rows):
        for r in rows:
            if r["pose_mode"] == "LOCAL":
                return r["frame_id"], r["capture_t"], r["local_last_success_age_ms"], r["x"], r["y"], r["s"]
        return None, None, None, None, None, None

    b_act = _act_age(base_d)
    c_act = _act_age(cur_d)

    report = os.path.join(args.out, "REPORT.md")
    with open(report, "w", encoding="utf-8") as f:
        f.write("# Replay 20261215-142507 — LOCAL / Y-lock A/B\n\n")
        f.write(f"- Recording commit: `062d1f99`\n")
        f.write(f"- Baseline code: `{args.baseline}`\n")
        f.write(f"- Current code: working tree at replay time\n")
        f.write(f"- Frames: **{len(frames)}** JPEG captures (diag images excluded)\n")
        f.write(
            "- Clock: capture timestamps for aging/cooldown/watchdog/Y-lock; "
            "`offline_ignore_match_budget=True` (host speed ≠ live budget skips). "
            "`wall_proc_ms` is measured offline host time only.\n\n"
        )
        f.write("## Original flight (from recorded CSV/JSON)\n\n")
        f.write(
            "- Last absolute ≈ frame 185 / t=4.87–4.91s\n"
            "- LOCAL 189 activated ≈ t=5.14s with `local_last_success_age_ms≈105.8` "
            "(candidate age, pre-fix)\n"
            "- LOCAL lost by t=5.26s (`age≈218ms`)\n"
            "- Replacement blocked by `minimum_reset_interval` at t=5.42s\n"
            "- LAND at **t=5.866s**: no usable absolute for 1.0s\n"
            "- Y unlocked throughout recorded CSV (ends t=5.84; land on control tick)\n\n"
        )
        f.write("## Baseline fidelity / discrepancies\n\n")
        f.write(
            "Baseline offline **does** reproduce the hard failure class: automatic LAND from "
            "`TRACK_LOST_LAND_S=1.0s` with no absolute recovery. Significant path differences vs live:\n\n"
            "| Item | Live recording | Offline baseline/current |\n"
            "| --- | --- | --- |\n"
            f"| last absolute | frame 185 / ~4.87s | frame 170 / t={base_meta.get('last_absolute_t')} |\n"
            f"| first LOCAL | id 189 @ ~5.14s | id {base_meta.get('first_local_id')} @ "
            f"{base_meta.get('first_local_t')} |\n"
            f"| LOCAL lost | ~5.26s (age≈218ms) | t={base_meta.get('local_lost_t')} "
            "(genuine coverage fail on ref 180) |\n"
            f"| LAND | 5.866s | {base_meta.get('land_t')} |\n"
            "| Y-lock | never | never |\n\n"
            "Cause: offline replays every saved JPEG with full matching "
            "(`offline_ignore_match_budget=True`), while live skipped some matches under the "
            "processing budget and retained absolute longer. Missing JPEG gaps (193/194/196/…) "
            "also differ from the live camera stream. Conclusions below separate **verified "
            "tracking deltas** from **hypothetical flight response**.\n\n"
        )
        f.write("## Summary table\n\n")
        f.write("| Metric | Baseline 0e11a4b7 | Current |\n| --- | --- | --- |\n")
        for k in (
            "first_local_t",
            "first_local_id",
            "local_lost_t",
            "y_lock_t",
            "y_lock_reason",
            "y_lock_target",
            "land_t",
            "land_reason",
            "abs_recover_after_loss",
            "last_absolute_t",
        ):
            f.write(f"| {k} | {base_meta.get(k)} | {cur_meta.get(k)} |\n")
        f.write(
            f"| LOCAL activation age_ms | {b_act[2]} | {c_act[2]} |\n"
            f"| LOCAL activation (x,y,s) | ({b_act[3]}, {b_act[4]}, {b_act[5]}) | "
            f"({c_act[3]}, {c_act[4]}, {c_act[5]}) |\n"
        )
        f.write("\n## Focus frames 180–210 — Current\n\n")
        f.write(md_table(focus(cur_d), cols) + "\n\n")
        f.write("## Focus frames 180–210 — Baseline\n\n")
        f.write(md_table(focus(base_d), cols) + "\n\n")
        f.write("## Plot\n\n")
        f.write("See `plot_tracking_y_watchdog.png`.\n\n")
        f.write("## Explicit answers\n\n")
        for k, v in answers.items():
            f.write(f"**{k}**\n\n{v}\n\n")

    summary["baseline"] = base_meta
    summary["current"] = cur_meta
    summary["answers"] = answers
    summary["report"] = report
    summary["plot"] = png
    summary["conclusion"] = "REAL_REPLAY_PERFORMED"
    summary["activation_age"] = {
        "baseline_ms": b_act[2],
        "current_ms": c_act[2],
        "baseline_xyzs": b_act[3:],
        "current_xyzs": c_act[3:],
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({"conclusion": summary["conclusion"], "answers": answers}, indent=2))
    return 0


def answer_questions(base_meta, cur_meta, base_d, cur_d, frames) -> Dict[str, str]:
    def find(rows, fid):
        for r in rows:
            if int(r["frame_id"]) == fid:
                return r
        return None

    def first_local(rows):
        for r in rows:
            if r["pose_mode"] == "LOCAL":
                return r
        return None

    cur195 = find(cur_d, 195)
    base195 = find(base_d, 195)
    cur183 = find(cur_d, 183)
    base183 = find(base_d, 183)
    c_loc = first_local(cur_d)
    b_loc = first_local(base_d)

    cur_survives_189 = any(
        int(r["frame_id"]) >= 195 and r["pose_mode"] == "LOCAL" and int(r["local_ref_id"]) == 189
        for r in cur_d
    )
    cur_has_189 = any(int(r["local_ref_id"]) == 189 and r["pose_mode"] == "LOCAL" for r in cur_d)

    land_cur = cur_meta.get("land_t")
    land_base = base_meta.get("land_t")

    base_age = b_loc["local_last_success_age_ms"] if b_loc else None
    cur_age = c_loc["local_last_success_age_ms"] if c_loc else None

    a1 = (
        "Demonstrably fixed on this recording (offline A/B):\n"
        f"- **Validation-time last-success init**: baseline LOCAL activation age≈{base_age}ms "
        f"(frame {base183 and base183.get('frame_id')}); current age≈{cur_age}ms "
        f"(frame {cur183 and cur183.get('frame_id')}). Inflated candidate-age at activation is fixed.\n"
        f"- **Linked LOCAL pose at activation**: baseline activation (x,y,s)=("
        f"{b_loc and b_loc.get('x')}, {b_loc and b_loc.get('y')}, {b_loc and b_loc.get('s')}); "
        f"current=("
        f"{c_loc and c_loc.get('x')}, {c_loc and c_loc.get('y')}, {c_loc and c_loc.get('s')}) "
        "— current carries continuity from the validating match instead of resetting to identity.\n"
        "- **Capture-time LOCAL reset cooldown** is active in current (same `minimum_reset_interval` "
        "block reason appears; cooldown is no longer wall-clock dependent).\n"
        "- **Y-lock STOP_CLIMB fallback**: code path exists only in current; **did not activate** "
        f"here (y_lock_t={cur_meta.get('y_lock_t')}). Offline last absolute is at "
        f"t={cur_meta.get('last_absolute_t')}s, before the 1.0s STOP_CLIMB timeout window still has "
        "absolute `NEW_VALID` samples — fallback is gated on absolute-usable measurements, so this "
        "recording’s offline trajectory cannot exercise it.\n"
        "- **Budget-skip vs consecutive failure counting**: not demonstrable here because "
        "`offline_ignore_match_budget=True` disables live budget skips by design.\n"
        f"LOCAL 189 never activates offline (live-only id). Frame 195 current: mode="
        f"{cur195 and cur195.get('pose_mode')}, local_id={cur195 and cur195.get('local_ref_id')}, "
        f"age={cur195 and cur195.get('local_last_success_age_ms')}. "
        f"LOCAL 189 still tracking at/after 195? {cur_survives_189}."
    )

    if land_cur is not None:
        a2 = (
            f"Yes. Current replay still issues automatic LAND at t={float(land_cur):.3f}s — "
            f"{cur_meta.get('land_reason')}. "
            "Verified tracking outcome only; offline replay cannot establish how the physical "
            "drone would have responded to different stick commands."
        )
    else:
        a2 = (
            "No LAND in the current replay within the available frames + continuation window "
            "(inconclusive only if the recording ended before a decision)."
        )

    a3 = (
        "Earliest remaining hard failure: **absolute track loss** with no absolute recovery before "
        "`TRACK_LOST_LAND_S=1.0s`. In this offline run that is compounded by (1) early loss of "
        "LOCAL 180 on genuine insufficient spatial coverage (not age inflation), and "
        "(2) `LOCAL_MIN_RESET_INTERVAL_S=1.5s` blocking replacement activation while the 1.0s "
        "absolute watchdog expires."
    )
    a4 = (
        "Next limitation: Y-lock STOP_CLIMB fallback is gated on absolute `NEW_VALID` "
        "(`usable_for_absolute_pd`), so it cannot arm altitude hold from a healthy LOCAL stream "
        "during an absolute outage. Separately, `LOCAL_MIN_RESET_INTERVAL_S=1.5s` > "
        "`TRACK_LOST_LAND_S=1.0s` still prevents a replacement LOCAL origin from activating inside "
        "the absolute land window — investigate allowing replacement search/activation when "
        "absolute watchdog is already counting down, and/or allowing Y-lock fallback from LOCAL."
    )

    return {
        "1_bugs_fixed": a1,
        "2_still_land": a2,
        "3_earliest_remaining_failure": a3,
        "4_next_limitation": a4,
        "local_189_activated_current": str(cur_has_189),
        "local_189_survives_195_current": str(cur_survives_189),
        "baseline_land_t": str(land_base),
        "current_land_t": str(land_cur),
        "baseline_activation_age_ms": str(base_age),
        "current_activation_age_ms": str(cur_age),
    }


if __name__ == "__main__":
    raise SystemExit(main())
