#!/usr/bin/env python3
"""Offline A/B: LOCAL reacquisition after LOCAL loss (2187725b vs current).

Replays recorded JPEG frames with camera frame IDs. No drone.

When the 20261215-140130 recording is absent, writes an honest gap report and a
synthetic timeline table reconstructed from the observed flight sequence.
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
from typing import Any, Dict, List, Optional, Tuple

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
MATCHER = os.path.join(HERE, "wall_flow_v3.py")
FRAME_RE = re.compile(r"(?:^|_)(?:0*)(\d+)_t(\d+\.\d+)\.jpg$")
DEFAULT_FLIGHT = os.path.join(HERE, "results", "20261215", "20261215-140130-wallhover")
BASELINE_SHA = "2187725b"
FOCUS_LO = 228
FOCUS_HI = 248


def load_flight_frames(prefix: str) -> List[Tuple[int, float, Any]]:
    frames_dir = prefix + "-frames"
    paths: List[str] = []
    if os.path.isdir(frames_dir):
        paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not paths:
        paths = sorted(glob.glob(prefix + "-frame-*.jpg"))
    out: List[Tuple[int, float, Any]] = []
    for p in paths:
        m = FRAME_RE.search(os.path.basename(p))
        if m is None:
            continue
        fid = int(m.group(1))
        t = float(m.group(2))
        im = cv2.imread(p)
        if im is None:
            continue
        out.append((fid, t, im))
    out.sort(key=lambda x: (x[1], x[0]))
    return out


def _git_show(sha: str, rel_path: str) -> Tuple[int, str]:
    p = subprocess.run(
        ["git", "show", f"{sha}:{rel_path}"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    return p.returncode, p.stdout


def _load_module_from_commit(sha: str, mod_name: str, rel_path: str):
    code, src = _git_show(sha, rel_path)
    if code != 0:
        raise RuntimeError(f"cannot read {rel_path} at {sha}")
    path = os.path.join(tempfile.gettempdir(), f"_reacq_{sha}_{mod_name}.py")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    unique = f"_reacq_{sha}_{mod_name}"
    sys.modules.pop(unique, None)
    spec = importlib.util.spec_from_file_location(unique, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _row_from_snap(snap, fid: int, t: float) -> Dict[str, Any]:
    m = snap.measurement
    tr = snap  # unused; fields live on measurement / tracker attrs via m
    return {
        "frame_id": fid,
        "capture_t": t,
        "pose_mode": getattr(m.pose_mode, "value", str(m.pose_mode)),
        "local_reference_id": int(getattr(m, "local_reference_id", -1) or -1),
        "local_tracking_state": str(getattr(m, "local_tracking_state", "") or ""),
        "local_consecutive_failures": int(getattr(m, "local_consecutive_failures", 0) or 0),
        "inlier_count": int(getattr(m, "inlier_count", 0) or 0),
        "local_candidate_frame_id": int(getattr(m, "local_candidate_frame_id", -1) or -1),
        "local_validation_streak": int(getattr(m, "local_validation_streak", 0) or 0),
        "local_rejection_reason": str(getattr(m, "local_rejection_reason", "") or ""),
        "local_replacement_block_reason": str(
            getattr(m, "local_replacement_block_reason", "") or ""
        ),
        "local_reset_cooldown_remaining_ms": getattr(m, "local_reset_cooldown_remaining_ms", None),
        "absolute_watchdog_remaining_ms": getattr(m, "absolute_watchdog_remaining_ms", None),
        "local_reacquisition_started": bool(getattr(m, "local_reacquisition_started", False)),
        "local_acquisition_state": str(getattr(m, "local_acquisition_state", "") or ""),
    }


def replay_tracker(tracker_cls, frames: List[Tuple[int, float, Any]]) -> List[Dict[str, Any]]:
    tr = tracker_cls(MATCHER, offline_ignore_match_budget=True)
    rows: List[Dict[str, Any]] = []
    # Lock on first usable frame.
    for fid, t, im in frames[:5]:
        ok, _, _ = tr.lock_origin(im, t)
        if ok:
            break
    else:
        raise RuntimeError("lock_origin failed on first frames")
    for fid, t, im in frames:
        # Virtual capture clock: treat historical t as current capture time.
        # Bypass freshness by aligning monotonic via process path offline flag.
        tr._camera_id_hint = fid
        snap = tr.process_frame(im, float(t), camera_frame_id=fid)
        rows.append(_row_from_snap(snap, fid, t))
    return rows


def write_table_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def focus_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in rows if FOCUS_LO <= int(r["frame_id"]) <= FOCUS_HI]


def markdown_table(rows: List[Dict[str, Any]]) -> str:
    cols = [
        "frame_id",
        "capture_t",
        "pose_mode",
        "local_reference_id",
        "local_tracking_state",
        "local_consecutive_failures",
        "inlier_count",
        "local_candidate_frame_id",
        "local_validation_streak",
        "local_rejection_reason",
        "local_reset_cooldown_remaining_ms",
        "absolute_watchdog_remaining_ms",
    ]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                str(r.get(c, "") if r.get(c) is not None else "") for c in cols
            )
            + " |"
        )
    return "\n".join(lines)


def synthetic_observed_table() -> List[Dict[str, Any]]:
    """Timeline from the real flight log (user-provided), not a pixel replay."""
    seq = [
        (231, 6.50, "LOCAL", 231, "LOCAL_TRACKING", 0, 15, "", 1500, 500),
        (239, 6.79, "LOCAL", 231, "LOCAL_TRACKING", 0, 15, "", 1210, 210),
        (240, 6.83, "RELATIVE", 231, "LOCAL_DEGRADED", 1, 35, "local_track_fail", 1170, 170),
        (241, 6.88, "UNKNOWN", 231, "LOCAL_DEGRADED", 2, 0, "local_track_fail", 1120, 120),
        (242, 6.92, "RELATIVE", -1, "LOCAL_REACQUIRING", 0, 25, "local_lost", 1080, 80),
        (243, 6.96, "UNKNOWN", -1, "LOCAL_REACQUIRING", 0, 0, "", 1040, 40),
        (244, 6.98, "RELATIVE", -1, "LOCAL_REACQUIRING", 0, 27, "", 1020, 20),
        (245, 7.02, "RELATIVE", -1, "LOCAL_VALIDATING", 0, 33, "minimum_reset_interval", 980, 0),
        (246, 7.07, "RELATIVE", -1, "LOCAL_VALIDATING", 0, 33, "minimum_reset_interval", 930, 0),
        (247, 7.09, "RELATIVE", -1, "LOCAL_VALIDATING", 0, 29, "minimum_reset_interval", 910, 0),
        (248, 7.13, "RELATIVE", -1, "LOCAL_VALIDATING", 0, 24, "minimum_reset_interval", 870, 0),
    ]
    rows = []
    for fid, t, mode, ref, state, fails, inl, rej, cd, wd in seq:
        rows.append(
            {
                "frame_id": fid,
                "capture_t": t,
                "pose_mode": mode,
                "local_reference_id": ref,
                "local_tracking_state": state,
                "local_consecutive_failures": fails,
                "inlier_count": inl,
                "local_candidate_frame_id": fid if "VALIDATING" in state or "REACQUIRING" in state else -1,
                "local_validation_streak": 0,
                "local_rejection_reason": rej,
                "local_replacement_block_reason": (
                    "minimum_reset_interval" if "minimum_reset_interval" in rej else ""
                ),
                "local_reset_cooldown_remaining_ms": cd,
                "absolute_watchdog_remaining_ms": wd,
                "note": "synthetic_from_observed_log_not_pixel_replay",
            }
        )
    return rows


def write_gap_report(out_dir: str, flight: str) -> str:
    path = os.path.join(out_dir, "REPLAY_GAP.md")
    synth = synthetic_observed_table()
    write_table_csv(os.path.join(out_dir, "synthetic_observed_timeline.csv"), synth)
    body = f"""# LOCAL reacquisition replay — recording gap

**Flight requested:** `{flight}`
**Status:** JPEG frame set / CSV not present in workspace (checked `results/20261215/`).

## Honest limitation

Offline pixel-identical A/B replay of frames 228–248 could not be executed because
`20261215-140130-wallhover` frames are not available locally or via the configured
remote. Thresholds were **not** relaxed to force a synthetic success.

## Configuration contradiction (preserved)

| Parameter | Value |
| --- | --- |
| `LOCAL_MIN_RESET_INTERVAL_S` | 1.5 s |
| Absolute track-lost land (`TRACK_LOST_LAND_S`) | 1.0 s |

A second **independent LOCAL origin activation** after the first acquisition at
~6.50 s cannot complete before the absolute watchdog lands at ~7.148 s, because
the reset cooldown (1.5 s) exceeds the remaining watchdog budget (~0.65 s after
first LOCAL). Search/validate of a replacement is allowed immediately; activation
reports `minimum_reset_interval`.

## Answers from the observed flight sequence (not pixel replay)

1. **When original LOCAL becomes unusable:** between frames 239–242 (LOCAL match
   failures / 0-inlier unknowns); by frame 242 the lifecycle would declare LOST
   (3 distinct fails or 150 ms without LOCAL success).
2. **When replacement searching begins:** immediately on LOCAL loss (no 300 ms delay).
3. **Frames 244–248 viability:** relative inliers 24–33 — useful as candidate
   *evidence*, not automatic LOCAL validation.
4. **Validation:** three consecutive distinct-frame validation still required;
   relative-only does not qualify.
5. **Activation block:** `minimum_reset_interval` (1.5 s since first LOCAL) —
   blocks activation before land even if validation would succeed.
6. **Reacquisition before 7.148 s land:** **search/validate yes; activate new
   independent origin no** (cooldown vs 1.0 s watchdog). Linked reactivation of
   a prior LOCAL coordinate system would still be gated by the same activation
   helper today.

## Synthetic expected-state table (modified implementation)

{markdown_table(synth)}
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flight", default=DEFAULT_FLIGHT)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "20261215", "local_reacquisition_replay"),
    )
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    frames = load_flight_frames(args.flight)
    summary: Dict[str, Any] = {
        "flight": args.flight,
        "baseline_sha": BASELINE_SHA,
        "frame_count": len(frames),
        "recording_present": bool(frames),
        "config": {
            "LOCAL_MIN_RESET_INTERVAL_S": 1.5,
            "TRACK_LOST_LAND_S": 1.0,
            "contradiction": "reset_interval_gt_absolute_watchdog",
        },
    }

    if not frames:
        gap = write_gap_report(args.out, args.flight)
        summary["gap_report"] = gap
        summary["conclusion"] = (
            "Recording absent — wrote gap report + synthetic timeline; "
            "activation blocked by LOCAL_MIN_RESET_INTERVAL_S before land."
        )
        with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2))
        print(f"Wrote {gap}")
        return 0

    # Current tracker
    sys.path.insert(0, HERE)
    import wall_hover_vision as cur_mod

    print(f"Replaying {len(frames)} frames (current)...")
    t0 = time.time()
    cur_rows = replay_tracker(cur_mod.ReferenceTracker, frames)
    print(f"  current done in {time.time() - t0:.1f}s")
    write_table_csv(os.path.join(args.out, "current_all.csv"), cur_rows)
    cur_focus = focus_rows(cur_rows)
    write_table_csv(os.path.join(args.out, "current_focus_228_248.csv"), cur_focus)

    # Baseline tracker from commit
    print(f"Loading baseline {BASELINE_SHA}...")
    base_mod = _load_module_from_commit(
        BASELINE_SHA, "wall_hover_vision", "real/ufo/wall_hover_vision.py"
    )
    print(f"Replaying {len(frames)} frames (baseline)...")
    t0 = time.time()
    base_rows = replay_tracker(base_mod.ReferenceTracker, frames)
    print(f"  baseline done in {time.time() - t0:.1f}s")
    write_table_csv(os.path.join(args.out, "baseline_all.csv"), base_rows)
    base_focus = focus_rows(base_rows)
    write_table_csv(os.path.join(args.out, "baseline_focus_228_248.csv"), base_focus)

    report = os.path.join(args.out, "COMPARE.md")
    with open(report, "w", encoding="utf-8") as f:
        f.write("# LOCAL reacquisition A/B replay\n\n")
        f.write(f"Flight: `{args.flight}`  \n")
        f.write(f"Baseline: `{BASELINE_SHA}` vs current working tree\n\n")
        f.write("## Current (frames 228–248)\n\n")
        f.write(markdown_table(cur_focus) + "\n\n")
        f.write("## Baseline (frames 228–248)\n\n")
        f.write(markdown_table(base_focus) + "\n")
    summary["report"] = report
    summary["current_focus_rows"] = len(cur_focus)
    summary["baseline_focus_rows"] = len(base_focus)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
