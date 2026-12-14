"""Offline replay for wall_hover — perception audit + deterministic FlightCore.

  python wall_hover_replay.py --mode both --start-mode auto --processing-model fixed
  python wall_hover_replay.py --mode deterministic --flight 153420 --start-mode post-arm
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2

from wall_hover_core import (
    ARM_TOTAL_S,
    CONTROL_PERIOD_S,
    ExternalEvents,
    FlightConfig,
    FlightCore,
    Phase,
    make_flight_config,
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

# Historical console flights start after arming (recording clock begins at flight start).
HISTORICAL_POST_ARM = frozenset(DEFAULT_FLIGHTS)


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
# Vision worker queue model (P1.1 / P1.3)
# ---------------------------------------------------------------------------

@dataclass
class SimFrame:
    fid: int
    capture_t: float
    payload: Any


@dataclass
class SimCompleted:
    fid: int
    capture_t: float
    ready_t: float
    snap: Any
    proc_s: float


@dataclass
class VisionSimWorker:
    """Models: busy processing one frame; latest waiting frame; completed mailbox."""

    proc_s: float = 0.04
    processing: Optional[Tuple[SimFrame, float]] = None  # (frame, start_t)
    waiting: Optional[SimFrame] = None
    mailbox: Optional[SimCompleted] = None  # latest completed, not yet consumed as NEW
    latest_completed: Optional[SimCompleted] = None
    last_consumed_fid: int = -1
    frames_received: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    measurements_completed: int = 0
    measurements_consumed: int = 0
    measurements_superseded: int = 0
    process_fn: Optional[Any] = None  # (fid, capture_t, payload) -> snap

    def on_frame(self, fid: int, capture_t: float, now: float, frame_payload: Any) -> None:
        self.frames_received += 1
        fr = SimFrame(fid=fid, capture_t=capture_t, payload=frame_payload)
        if self.processing is None:
            self.processing = (fr, now)
        else:
            if self.waiting is not None:
                self.frames_dropped += 1
            self.waiting = fr

    def _finish(self, now: float) -> None:
        if self.processing is None:
            return
        fr, start = self.processing
        if now + 1e-12 < start + self.proc_s:
            return
        snap = None
        if self.process_fn is not None:
            snap = self.process_fn(fr.fid, fr.capture_t, fr.payload)
        done = SimCompleted(fid=fr.fid, capture_t=fr.capture_t, ready_t=start + self.proc_s, snap=snap, proc_s=self.proc_s)
        self.frames_processed += 1
        self.measurements_completed += 1
        if self.mailbox is not None and self.mailbox.fid != self.last_consumed_fid:
            self.measurements_superseded += 1
        self.mailbox = done
        self.latest_completed = done
        self.processing = None
        if self.waiting is not None:
            nxt = self.waiting
            self.waiting = None
            self.processing = (nxt, now)

    def poll_completed(self, now: float) -> Optional[SimCompleted]:
        """Advance processing; return mailbox contents if a completion just happened or is pending."""
        # May complete multiple chained waiting frames if proc_s is tiny
        guard = 0
        while self.processing is not None and guard < 8:
            fr, start = self.processing
            if now + 1e-12 < start + self.proc_s:
                break
            self._finish(now)
            guard += 1
        return self.mailbox

    def mailbox_peek(self) -> Optional[SimCompleted]:
        return self.mailbox

    def consume_new(self) -> Optional[SimCompleted]:
        if self.mailbox is None:
            return None
        if self.mailbox.fid == self.last_consumed_fid:
            return None
        self.last_consumed_fid = self.mailbox.fid
        self.measurements_consumed += 1
        out = self.mailbox
        # Keep latest_completed for freshness; clear NEW mailbox identity via consumed id
        return out


def run_perception(frames, matcher) -> Dict:
    tr = ReferenceTracker(matcher)
    if len(frames) < 2:
        return {}
    t0, _, im0 = frames[0]
    ok, n, _ = tr.lock_origin(im0, 0.0)
    if not ok:
        return dict(origin_ok=False, origin_features=n, raw_valid_pct=0.0, absolute_pct=0.0)

    valid = abs_n = rel_n = total = 0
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
    longest_abs_run = 0.0

    for t, _p, im in frames[1:]:
        total += 1
        dt = max(0.0, t - prev_t)
        prev_t = t
        snap = tr.process_frame(im, t - t0)
        mm = snap.measurement
        proc.append(mm.processing_duration_ms)
        if mm.valid and mm.pose_mode == PoseMode.ABSOLUTE and mm.absolute_to_origin:
            valid += 1
            abs_n += 1
            if not in_abs:
                # Relocalization = absolute after a prior loss (not the initial lock streak)
                if first_abs_loss_t is not None and first_abs_relocalize_t is None:
                    first_abs_relocalize_t = t - t0
                in_abs = True
                abs_run_start = t - t0
            longest_abs_run = max(longest_abs_run, (t - t0) - abs_run_start)
            continuous_abs_s = longest_abs_run
            rel_run = lost_run = 0.0
        elif mm.valid and mm.pose_mode == PoseMode.RELATIVE:
            valid += 1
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
            if in_abs:
                if first_abs_loss_t is None:
                    first_abs_loss_t = t - t0
                    continuous_abs_s = max(continuous_abs_s, t - t0)
                in_abs = False
            lost_run += dt
            longest_lost = max(longest_lost, lost_run)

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
        fresh_usable_abs_pct=pct(abs_n, max(1, total)),
        proc=_stats(proc),
        first_abs_loss_s=na(first_abs_loss_t),
        continuous_abs_from_init_s=continuous_abs_s,
        longest_abs_interval_s=continuous_abs_s,
        first_abs_relocalize_s=na(first_abs_relocalize_t),
        longest_relative_only_s=longest_rel_only,
        longest_tracking_loss_s=longest_lost,
        soft_rekeys=tr.soft_rekeys,
        recovered_absolute=tr.recovered_matches,
        hover_declarations="N/A",
        false_hover_declarations="N/A",
        origin_geometrically_observable_after_loss="unlikely" if (first_abs_loss_t is not None and first_abs_relocalize_t is None) else "unknown",
        recovery_blocked_by_budget="N/A (no redesign; see soft_rekeys/recovered_absolute)",
        note=(
            "absolute breaks early when origin leaves view; relative≠absolute; "
            "no absolute recovery observed after first loss on these recordings"
            if first_abs_relocalize_t is None and first_abs_loss_t is not None
            else "absolute localization diagnostic"
        ),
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


def resolve_start_mode(flight_id: str, start_mode: str) -> Tuple[str, str]:
    if start_mode == "full":
        return "full", "explicit full timeline"
    if start_mode == "post-arm":
        return "post-arm", "explicit post-arm init"
    # auto
    if flight_id in HISTORICAL_POST_ARM:
        return "post-arm", "historical recording starts after arming (console flight clock)"
    return "full", "unknown recording; default full"


def run_deterministic_controller(
    frames,
    matcher,
    *,
    flight_id: str = "",
    start_mode: str = "auto",
    processing_model: str = "fixed",
    fixed_proc_s: float = 0.04,
    event_trace: bool = False,
) -> Dict:
    if len(frames) < 2:
        return {}

    mode, mode_why = resolve_start_mode(flight_id, start_mode)
    ctrl = wall_hover.WallHoverControl(pitch_bias=0, trim=(0, 0, 0))
    # Production defaults; only hold_secs shortened for offline end bound
    cfg = make_flight_config(
        want_fly=True,
        hold_secs=30.0,
        persist_trim=False,
        debug_roll_zero=False,
    )
    core = FlightCore(ctrl, cfg, fence_fn=wall_hover.fence)
    tracker = ReferenceTracker(matcher)

    t0_rec = frames[0][0]
    # Virtual clock: use small positive epoch so capture_t=0 is not special-cased elsewhere
    V0 = 0.0
    v_t = V0
    core.begin(v_t)

    ages = []
    proc = []
    phase_time = {p.value: 0.0 for p in Phase}
    last_phase = core.state.phase
    last_phase_t = v_t
    control_ticks = 0
    max_ctrl_delay = 0.0
    trace: List[str] = []

    def process_fn(fid, capture_t, payload):
        snap = tracker.process_frame(payload, capture_t)
        proc.append(snap.measurement.processing_duration_ms)
        return snap

    if processing_model == "fixed":
        proc_s = fixed_proc_s
    elif processing_model == "measured":
        proc_s = fixed_proc_s  # seed; updated per frame below
    else:
        proc_s = fixed_proc_s

    worker = VisionSimWorker(proc_s=proc_s, process_fn=process_fn)
    frame_i = 0

    # --- initialize per start mode ---
    ok, n, m0 = tracker.lock_origin(frames[0][2], V0)
    if not ok:
        return dict(termination="origin lock failed", start_mode=mode)

    from wall_hover_vision import TrackerSnapshot

    latest_snap = tracker._snap(m0)
    if mode == "full":
        ev = ExternalEvents(
            new_frame=True,
            frame_capture_t=V0,
            origin_lock_result=(True, n),
            latest_snap=latest_snap,
            worker_ok=True,
        )
        core.tick(V0, ev)
        frame_i = 1
        if event_trace:
            trace.append(f"t={V0:.3f} origin_lock features={n} phase={core.state.phase.value}")
    else:
        # post-arm: skip arming; controller ready to climb with origin already locked
        st = core.state
        st.origin_locked = True
        st.armed = True
        st.post_arm_ok = True
        st.phase = Phase.TAKEOFF
        st.takeoff_t0 = V0
        st.t_ref = 0.0
        st.t_arm_done = 0.0
        st.t_post_arm_ok = 0.0
        st.last_usable_mono = V0
        st.last_usable_capture_t = V0
        st.last_frame_mono = V0
        st.min_usable_capture_t = -1.0
        st.end_mono = V0 + cfg.climb_give_up + cfg.alt_lock_give_up_s + cfg.hold_secs
        frame_i = 1
        if event_trace:
            trace.append(f"t={V0:.3f} POST-ARM init (skip arming) features={n}")

    next_ctrl = V0 + CONTROL_PERIOD_S
    end_v = V0 + (frames[-1][0] - t0_rec) + 2.0
    pending_new: Optional[Any] = None  # snap waiting to be consumed as NEW

    while v_t <= end_v and core.state.reason is None:
        # Frame arrivals
        while frame_i < len(frames) and (frames[frame_i][0] - t0_rec) <= (v_t - V0) + 1e-9:
            cap = V0 + (frames[frame_i][0] - t0_rec)
            if processing_model == "measured":
                t0m = time.monotonic()
                _ = tracker.process_frame  # duration measured inside process_fn
                # process_fn will run when worker finishes; for measured, set proc from actual call
                def _pf(fid, capture_t, payload, _tr=tracker, _proc=proc):
                    t1 = time.monotonic()
                    snap = _tr.process_frame(payload, capture_t)
                    dt = time.monotonic() - t1
                    _proc.append(snap.measurement.processing_duration_ms)
                    worker.proc_s = max(0.001, dt)
                    return snap

                worker.process_fn = _pf
            worker.on_frame(fid=frame_i, capture_t=cap, now=v_t, frame_payload=frames[frame_i][2])
            if event_trace and flight_id == "153420":
                trace.append(f"t={v_t:.3f} frame_arrive id={frame_i} cap={cap:.3f}")
            frame_i += 1

        # Complete processing into mailbox (does not consume)
        worker.poll_completed(v_t)
        if worker.mailbox is not None and worker.mailbox.fid != worker.last_consumed_fid:
            pending_new = worker.mailbox.snap
            if event_trace and flight_id == "153420" and worker.mailbox.ready_t <= v_t + 1e-9:
                if not hasattr(worker, "_traced_ready"):
                    worker._traced_ready = set()
                if worker.mailbox.fid not in worker._traced_ready:
                    worker._traced_ready.add(worker.mailbox.fid)
                    trace.append(f"t={v_t:.3f} meas_ready fid={worker.mailbox.fid}")

        if worker.latest_completed is not None:
            latest_snap = worker.latest_completed.snap

        if v_t + 1e-12 >= next_ctrl:
            t_wall0 = time.monotonic()
            control_ticks += 1
            if core.state.phase != last_phase:
                phase_time[last_phase.value] = phase_time.get(last_phase.value, 0) + (v_t - last_phase_t)
                last_phase = core.state.phase
                last_phase_t = v_t

            # Consume at most one NEW measurement from mailbox
            new_snap = None
            consumed = worker.consume_new()
            if consumed is not None:
                new_snap = consumed.snap
                if event_trace and flight_id == "153420":
                    trace.append(
                        f"t={v_t:.3f} meas_consumed fid={consumed.fid} phase={core.state.phase.value}"
                    )

            ev = ExternalEvents(
                new_snap=new_snap,
                latest_snap=latest_snap,
                worker_ok=True,
                new_frame=False,
            )
            # Refresh last_frame_mono if frames keep arriving
            if frame_i > 1:
                core.state.last_frame_mono = v_t
            d = core.tick(v_t, ev)
            if latest_snap is not None:
                ages.append(1000.0 * max(0.0, v_t - latest_snap.measurement.capture_t))
            max_ctrl_delay = max(max_ctrl_delay, time.monotonic() - t_wall0)
            next_ctrl += CONTROL_PERIOD_S
            if event_trace and flight_id == "153420" and (control_ticks <= 5 or d.note or d.reason):
                trace.append(
                    f"t={v_t:.3f} ctrl tick={control_ticks} phase={d.phase.value} "
                    f"kind={d.meas_kind.value} thr={d.req_thr} reason={d.reason}"
                )
            if d.reason:
                break

        # Advance virtual time
        candidates = [next_ctrl]
        if frame_i < len(frames):
            candidates.append(V0 + (frames[frame_i][0] - t0_rec))
        if worker.processing is not None:
            fr, start = worker.processing
            candidates.append(start + worker.proc_s)
        future = [c for c in candidates if c > v_t + 1e-12]
        v_t = min(future) if future else v_t + CONTROL_PERIOD_S

    phase_time[last_phase.value] = phase_time.get(last_phase.value, 0) + (v_t - last_phase_t)
    st = core.state
    out = dict(
        mode="deterministic",
        start_mode=mode,
        start_mode_reason=mode_why,
        processing_model=processing_model,
        frames=len(frames),
        control_ticks=control_ticks,
        frames_received=worker.frames_received,
        frames_processed=worker.frames_processed,
        frames_dropped=worker.frames_dropped,
        measurements_completed=worker.measurements_completed,
        measurements_consumed=worker.measurements_consumed,
        measurements_superseded=worker.measurements_superseded,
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
        lifted=int(st.lifted),
        config_overrides="hold_secs=30 only",
    )
    if event_trace:
        out["event_trace"] = trace
    return out


def _print(label, row):
    if not row:
        print(f"  {label}: (empty)")
        return
    proc = row.get("proc") or {}
    print(
        f"  {label}: start={row.get('start_mode', '')} valid={row.get('raw_valid_pct', float('nan'))} "
        f"abs={row.get('absolute_pct', 'n/a')} "
        f"first_abs_loss={row.get('first_abs_loss_s', row.get('t_track_loss', 'n/a'))} "
        f"term={row.get('termination', '')} "
        f"arm={row.get('t_arm_done', 'n/a')} climb={row.get('t_climb', 'n/a')} "
        f"proc_p95={proc.get('p95', float('nan')):.1f}ms"
    )


def _flatten(prefix, d, out=None):
    out = out or {}
    for k, v in d.items():
        if k == "event_trace":
            continue
        key = f"{prefix}_{k}" if prefix else k
        if isinstance(v, dict) and set(v.keys()) <= {"med", "p95", "mx"}:
            for sk, sv in v.items():
                out[f"{key}_{sk}"] = sv
        elif isinstance(v, dict):
            _flatten(key, v, out)
        else:
            out[key] = v
    return out


def compare_flight(fid, matcher, mode, start_mode, processing_model):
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
        d = run_deterministic_controller(
            frames,
            matcher,
            flight_id=fid,
            start_mode=start_mode,
            processing_model=processing_model,
            event_trace=(fid == "153420"),
        )
        _print("DETERMINISTIC", d)
        out["deterministic"] = d
        if d.get("event_trace"):
            print("  --- event trace (153420) ---")
            for line in d["event_trace"][:60]:
                print("   ", line)
            if len(d["event_trace"]) > 60:
                print(f"    ... ({len(d['event_trace'])} lines total)")
    return out


def run_wallclock(flight_id: str, matcher: str, *, max_wall_s: float = 12.0) -> Dict:
    """Production VisionWorker + FlightCore with mocked drone; frames at recorded cadence."""
    import threading
    from wall_hover_runtime import run_control_loop

    frames = load_frames(flight_id)
    if len(frames) < 2:
        return {}

    class _Lock:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class MockDrone:
        def __init__(self):
            self.lock = _Lock()
            self.sticks = dict(roll=128, pitch=128, thr=128, yaw=128)
            self.active = False
            self.armed = False
            self.emergencies = 0
            self.lands = 0
            self.tx_log = []

        def emergency(self):
            self.emergencies += 1
            self.sticks.update(roll=128, pitch=128, thr=0, yaw=128)

        def land(self):
            self.lands += 1

        def note_stick_request(self):
            self.tx_log.append(dict(self.sticks))

    class MockVideo:
        def __init__(self):
            self.frame = None

        def set_frame(self, im):
            self.frame = im

    drone = MockDrone()
    video = MockVideo()
    safety_log: List[str] = []
    stop = threading.Event()
    t0_rec = frames[0][0]
    span = frames[-1][0] - t0_rec

    def feeder():
        wall0 = time.monotonic()
        for t_rec, _p, im in frames:
            if stop.is_set():
                break
            target = wall0 + (t_rec - t0_rec)
            while time.monotonic() < target and not stop.is_set():
                time.sleep(0.001)
            video.set_frame(im.copy())
            if time.monotonic() - wall0 >= max_wall_s:
                break
        # Hold last frame briefly so watchdog can fire on real worker latency
        end = time.monotonic() + 1.2
        while time.monotonic() < end and not stop.is_set():
            time.sleep(0.02)

    th = threading.Thread(target=feeder, daemon=True)
    th.start()
    out_dir = os.path.join(RESULTS, f"_wallclock_{flight_id}")
    os.makedirs(out_dir, exist_ok=True)

    def _note(msg):
        print(f"  wallclock: {msg}")

    wall0 = time.monotonic()
    reason, out = run_control_loop(
        drone=drone,
        video=video,
        secs=min(max_wall_s, span + 2.0),
        ctrl=wall_hover.WallHoverControl(pitch_bias=0, trim=(0, 0, 0)),
        matcher_path=matcher,
        msvcrt=None,
        fly=True,
        persist_trim=False,
        out=out_dir,
        note=_note,
        save_reference_frame=lambda *_a, **_k: None,
        push_flight_artifacts_to_git=lambda *_a, **_k: None,
        arm_motors=lambda *_a, **_k: None,
        save_trim=lambda *_a, **_k: None,
        fence=wall_hover.fence,
        CLIMB_THR=wall_hover.CLIMB_THR,
        CLIMB_GIVE_UP=wall_hover.CLIMB_GIVE_UP,
        Y_CLIMB_PX=wall_hover.Y_CLIMB_PX,
        LIFT_PX=wall_hover.LIFT_PX,
        STOP_CLIMB_AFTER_S=wall_hover.STOP_CLIMB_AFTER_S,
        STOP_CLIMB_THR=wall_hover.STOP_CLIMB_THR,
        FLOAT_THR=wall_hover.FLOAT_THR,
        VY_LOCK_THRESH_PX_S=wall_hover.VY_LOCK_THRESH_PX_S,
        VY_LOCK_STREAK=wall_hover.VY_LOCK_STREAK,
        ALT_LOCK_GIVE_UP_S=wall_hover.ALT_LOCK_GIVE_UP_S,
        CLOSE_START=wall_hover.CLOSE_START,
        CLOSE_STEP=wall_hover.CLOSE_STEP,
        CLOSE_STEP_S=wall_hover.CLOSE_STEP_S,
        CLOSE_MAX_EXTRA=wall_hover.CLOSE_MAX_EXTRA,
        CLOSE_SETTLE_DS=wall_hover.CLOSE_SETTLE_DS,
        CLOSE_VS_RELIEF=wall_hover.CLOSE_VS_RELIEF,
        TAKEOFF_ROLL_GAIN=wall_hover.TAKEOFF_ROLL_GAIN,
        TAKEOFF_PITCH_GAIN=wall_hover.TAKEOFF_PITCH_GAIN,
        TAKEOFF_ROLL_LIMIT=wall_hover.TAKEOFF_ROLL_LIMIT,
        CLOSE_ROLL_LIMIT=wall_hover.CLOSE_ROLL_LIMIT,
        TAKEOFF_CLOSE_STEP=wall_hover.TAKEOFF_CLOSE_STEP,
        DEBUG_ROLL_ZERO=False,
        on_safety_action=lambda kind: safety_log.append(kind),
    )
    stop.set()
    th.join(timeout=1.0)
    elapsed = time.monotonic() - wall0
    return dict(
        mode="wallclock",
        flight=flight_id,
        termination=reason,
        wall_s=elapsed,
        emergencies=drone.emergencies,
        safety_callbacks=list(safety_log),
        tx_samples=len(drone.tx_log),
        note="hardware-dependent VisionWorker; camera timeline not accelerated",
        out=out,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matcher", default=DEFAULT_MATCHER)
    ap.add_argument("--flight", action="append", dest="flights")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--mode", default="both", choices=("perception", "deterministic", "both", "compare", "wallclock"))
    ap.add_argument("--start-mode", default="auto", choices=("full", "post-arm", "auto"))
    ap.add_argument("--processing-model", default="fixed", choices=("fixed", "recorded", "measured"))
    ap.add_argument("--fixed-proc-ms", type=float, default=40.0)
    ap.add_argument("--csv-out", default=os.path.join(RESULTS, "wall_hover_replay_compare.csv"))
    ap.add_argument("--wallclock-max-s", type=float, default=12.0)
    args = ap.parse_args()
    flights = args.flights or DEFAULT_FLIGHTS
    if args.mode == "wallclock":
        for fid in flights:
            print(f"\n=== wallclock flight {fid} ===")
            row = run_wallclock(fid, args.matcher, max_wall_s=args.wallclock_max_s)
            print(
                f"  term={row.get('termination')} wall_s={row.get('wall_s'):.2f} "
                f"safety={row.get('safety_callbacks')} emerg={row.get('emergencies')}"
            )
        return
    mode = "perception" if args.mode == "compare" else args.mode

    rows = []
    for fid in flights:
        blocks = compare_flight(
            fid, args.matcher, mode, args.start_mode, args.processing_model
        )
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
        "\nConsole on origin/main still lands after run_loop unless this branch's console "
        "(on_safety_action) is used. Integrate console.py to main separately for callback semantics."
    )
    print("Unmeasured metrics are N/A. Recorded video is not a physics simulator.")


if __name__ == "__main__":
    main()
