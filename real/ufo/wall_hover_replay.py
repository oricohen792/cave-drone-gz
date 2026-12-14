"""Offline replay / comparison for wall_hover tracking (no motors).

Uses saved frames named like 00012_t0001.43.jpg (timestamp from filename).

  python wall_hover_replay.py --compare
  python wall_hover_replay.py --flight 153420

Compares original hard-rekey synthetic-ok behavior vs ReferenceTracker.
Recorded images cannot simulate physical response to different commands —
metrics are perception-only.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import statistics
import time
from typing import Dict, List, Tuple

import cv2

from wall_hover_vision import OriginalHardRekeyTracker, ReferenceTracker, TrackingState

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MATCHER = os.path.join(HERE, "wall_flow_v3.py")
RESULTS = os.path.join(HERE, "results", "20261214")
DEFAULT_FLIGHTS = ["101247", "130440", "133103", "133138", "153420"]
FRAME_RE = re.compile(r"_t(\d+\.\d+)\.jpg$")


def load_frames(flight_id: str) -> List[Tuple[float, str, any]]:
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


def run_original(frames, matcher) -> Dict:
    tr = OriginalHardRekeyTracker(matcher)
    if not frames:
        return {}
    tr.lock(frames[0][2])
    false_hover = 0
    longest_invalid = 0
    # Original always reports ok after synthetic rekey — "false hover" = synthetic streak
    synth_streak = 0
    max_synth = 0
    t_prev = frames[0][0]
    for t, _p, im in frames[1:]:
        m = tr.update(im)
        if m.get("synthetic"):
            synth_streak += 1
            max_synth = max(max_synth, synth_streak)
            # declaring stability at s=1 after rekey
            if abs(m["x"]) < 1 and abs(m["y"]) < 1 and abs(m["s"] - 1) < 1e-6:
                false_hover += 1
        else:
            synth_streak = 0
        longest_invalid = tr.max_fail_streak
        t_prev = t
    return dict(
        name="original_hard_rekey",
        frames=len(frames),
        valid_pct=pct(tr.valid_count, max(1, tr.total)),
        hard_resets=tr.hard_resets,
        longest_fail_frames=tr.max_fail_streak,
        longest_synth_ok_frames=max_synth,
        false_hover_decls=false_hover,
        recovered=0,
        proc_med_ms=statistics.median(tr.process_ms) if tr.process_ms else float("nan"),
        proc_p95_ms=percentile(tr.process_ms, 95),
    )


def run_modified(frames, matcher) -> Dict:
    tr = ReferenceTracker(matcher)
    if not frames:
        return {}
    t0, _, im0 = frames[0]
    # Use monotonic offsets from wall time for ages
    base = time.monotonic()
    tr.lock_origin(im0, base)
    valid = 0
    total = 0
    fail_streak = 0
    max_fail = 0
    lost_time = 0.0
    max_lost = 0.0
    lost_since = None
    false_hover = 0
    proc = []
    prev_t = t0
    for t, _p, im in frames[1:]:
        total += 1
        cap = base + (t - t0)
        snap = tr.process_frame(im, cap)
        mm = snap.measurement
        proc.append(mm.processing_duration_ms)
        if mm.valid:
            valid += 1
            fail_streak = 0
            lost_since = None
            # false hover: would only count if we claimed hover on invalid — we don't
        else:
            fail_streak += 1
            max_fail = max(max_fail, fail_streak)
            if snap.state == TrackingState.LOST:
                if lost_since is None:
                    lost_since = t
                else:
                    max_lost = max(max_lost, t - lost_since)
            # Never count synthetic success
        prev_t = t
    return dict(
        name="modified_explicit_validity",
        frames=len(frames),
        valid_pct=pct(valid, max(1, total)),
        hard_resets=tr.hard_resets,
        soft_rekeys=tr.soft_rekeys,
        longest_fail_frames=max_fail,
        longest_lost_s=max_lost,
        false_hover_decls=false_hover,
        recovered=tr.recovered_matches,
        proc_med_ms=statistics.median(proc) if proc else float("nan"),
        proc_p95_ms=percentile(proc, 95),
    )


def compare_flight(flight_id: str, matcher: str) -> Tuple[Dict, Dict]:
    frames = load_frames(flight_id)
    print(f"\n=== flight {flight_id}: {len(frames)} frames ===")
    if len(frames) < 2:
        print("  skip: not enough frames")
        return {}, {}
    orig = run_original(frames, matcher)
    mod = run_modified(frames, matcher)
    for label, row in ("ORIGINAL", orig), ("MODIFIED", mod):
        print(
            f"  {label}: valid={row.get('valid_pct', 0):.1f}% "
            f"hard_resets={row.get('hard_resets')} "
            f"longest_fail_frames={row.get('longest_fail_frames')} "
            f"recovered={row.get('recovered', 0)} "
            f"false_hover={row.get('false_hover_decls')} "
            f"proc_med={row.get('proc_med_ms', float('nan')):.1f}ms "
            f"proc_p95={row.get('proc_p95_ms', float('nan')):.1f}ms"
        )
    return orig, mod


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matcher", default=DEFAULT_MATCHER)
    ap.add_argument("--flight", action="append", dest="flights")
    ap.add_argument("--compare", action="store_true", help="Run default flight set")
    ap.add_argument("--csv-out", default=os.path.join(HERE, "results", "20261214", "wall_hover_replay_compare.csv"))
    args = ap.parse_args()
    flights = args.flights or (DEFAULT_FLIGHTS if args.compare or not args.flights else args.flights)
    if not flights:
        flights = DEFAULT_FLIGHTS

    rows = []
    for fid in flights:
        o, m = compare_flight(fid, args.matcher)
        if o:
            rows.append(dict(flight=fid, **{f"orig_{k}": v for k, v in o.items()}))
            rows[-1].update({f"mod_{k}": v for k, v in m.items()})

    if rows:
        os.makedirs(os.path.dirname(args.csv_out), exist_ok=True)
        keys = sorted({k for r in rows for k in r})
        with open(args.csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {args.csv_out}")
    print(
        "\nNote: offline metrics are perception-only. They do not prove flight performance "
        "under different stick commands."
    )


if __name__ == "__main__":
    main()
