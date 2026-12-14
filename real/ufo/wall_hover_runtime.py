"""Control / safety loop for wall_hover: independent of camera arrival and vision latency."""
from __future__ import annotations

import csv
import os
import queue
import threading
import time
from typing import Any, Optional

import cv2

from wall_hover_vision import PoseMode, TrackingState, VisionWorker, ReferenceTracker


CONTROL_PERIOD_S = 0.02
MEASUREMENT_STALE_MS = 250.0
TRACK_LOST_LAND_S = 1.0
HOVER_CONFIRM_STREAK = 12  # ~0.24s of absolute TRACKING at 50Hz
REF_ACQUIRE_TIMEOUT_S = 8.0


class AsyncRecorder:
    """JPEG + video writer off the control thread."""

    def __init__(self, frames_dir: str, video_path: str):
        self.frames_dir = frames_dir
        self._q: queue.Queue = queue.Queue(maxsize=8)
        self._stop = threading.Event()
        self._dropped = 0
        self._vw = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
        self._thread = threading.Thread(target=self._loop, daemon=True, name="wall_hover_rec")
        self.frame_i = 0

    def start(self) -> None:
        os.makedirs(self.frames_dir, exist_ok=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=0.2)
        self._vw.release()

    def submit(self, frame, t_rel: float) -> None:
        self.frame_i += 1
        item = (self.frame_i, t_rel, frame.copy())
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            self._dropped += 1
            try:
                self._q.put_nowait(item)
            except queue.Full:
                self._dropped += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                break
            idx, t_rel, fr = item
            small = fr if fr.shape[1] == 320 and fr.shape[0] == 240 else cv2.resize(fr, (320, 240))
            path = os.path.join(self.frames_dir, f"{idx:05d}_t{t_rel:07.2f}.jpg")
            cv2.imwrite(path, small, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            self._vw.write(small)


def run_control_loop(
    *,
    drone,
    video,
    secs: float,
    ctrl,
    matcher_path: str,
    msvcrt,
    fly: bool,
    persist_trim: bool,
    out: str,
    note,
    save_reference_frame,
    push_flight_artifacts_to_git,
    arm_motors,
    save_trim,
    fence,
    # constants from wall_hover
    CLIMB_THR,
    CLIMB_GIVE_UP,
    Y_CLIMB_PX,
    LIFT_PX,
    STOP_CLIMB_AFTER_S,
    STOP_CLIMB_THR,
    FLOAT_THR,
    VY_LOCK_THRESH_PX_S,
    VY_LOCK_STREAK,
    ALT_LOCK_GIVE_UP_S,
    CLOSE_START,
    CLOSE_STEP,
    CLOSE_STEP_S,
    CLOSE_MAX_EXTRA,
    CLOSE_SETTLE_DS,
    CLOSE_VS_RELIEF,
    TAKEOFF_ROLL_GAIN,
    TAKEOFF_PITCH_GAIN,
    TAKEOFF_ROLL_LIMIT,
    CLOSE_ROLL_LIMIT,
    TAKEOFF_CLOSE_STEP,
    DEBUG_ROLL_ZERO,
):
    frames_dir = os.path.join(out, "frames")
    log_path = os.path.join(out, "log.csv")
    log_fp = open(log_path, "w", newline="")
    log = csv.writer(log_fp)
    log.writerow(
        (
            "t phase ok x y s n rekeys "
            "vx vy vs ignore_y armed hover_thr close_extra "
            "roll pitch thr trim_r trim_p trim_t roll_push "
            "frame_id measurement_id frame_capture_time "
            "processing_duration_ms measurement_age_ms control_loop_dt_ms "
            "tracking_state measurement_valid pose_mode "
            "reference_id match_method inlier_count spatial_coverage "
            "reprojection_error scale_confidence "
            "consecutive_tracking_failures time_since_last_valid_match "
            "requested_roll requested_pitch requested_throttle "
            "last_transmitted_roll last_transmitted_pitch last_transmitted_throttle "
            "command_transmission_timestamp tx_seq "
            "reason_for_reference_change reason_for_state_transition "
            "absolute_to_origin hover_confirm_streak confirmed_hover"
        ).split()
    )

    recorder = AsyncRecorder(frames_dir, os.path.join(out, "video.mp4"))
    recorder.start()

    # P0.1: never arm / climb before a valid reference.
    want_fly = bool(fly)
    armed = False
    if not want_fly:
        armed = False

    tracker = ReferenceTracker(matcher_path)
    vision = VisionWorker(tracker)
    vision.start()

    note(
        f"wall_hover: matcher={os.path.basename(matcher_path)} trim={ctrl.trim.tolist()} "
        f"pitch_bias={ctrl.pitch_bias:+.0f} persist_trim={int(persist_trim)} | "
        f"WAITING_FOR_REFERENCE before arm; control@{1.0/CONTROL_PERIOD_S:.0f}Hz; "
        f"land if no usable absolute meas >={TRACK_LOST_LAND_S:.1f}s"
    )

    t0 = time.monotonic()
    end_mono = t0 + REF_ACQUIRE_TIMEOUT_S + CLIMB_GIVE_UP + ALT_LOCK_GIVE_UP_S + secs
    reason = None
    last_frame = None
    last_frame_t = 0.0
    origin_locked = False
    climb_t = None
    lifted = False
    lift_t = None
    stopping = False
    hover_thr = None
    ramp = 0
    alt_locked = False
    alt_lock_t = None
    confirmed_hover = False
    hover_streak = 0
    ignore_y = True
    close_since = None
    close_extra = 0
    close_peak_s = 1.0
    close_relieved = False
    close_last_step_t = None
    thr_hold_wall_noted = False
    last_usable_t: Optional[float] = None
    last_meas_capture_t: Optional[float] = None
    y_baseline = 0.0  # altitude image baseline at alt lock
    phase = "wait_ref"
    ctrl.reset_motion()
    tick_id = 0

    next_tick = time.monotonic()
    prev_tick = next_tick

    try:
        while time.monotonic() < end_mono and reason is None:
            now = time.monotonic()
            if now < next_tick:
                time.sleep(min(0.002, next_tick - now))
                continue
            dt_loop = now - prev_tick
            prev_tick = now
            next_tick = now + CONTROL_PERIOD_S
            t_rel = now - t0
            tick_id += 1

            # --- manual intervention every tick ---
            if msvcrt is not None and msvcrt.kbhit():
                if msvcrt.getch() == b" ":
                    if want_fly:
                        drone.emergency()
                    note("SPACE: motors off")
                    time.sleep(1.6)
                    reason = "stop"
                    break
                reason = "key: land"
                break

            # --- camera: non-blocking ---
            fr = getattr(video, "frame", None)
            if fr is not None and fr is not last_frame:
                last_frame = fr
                last_frame_t = now
                recorder.submit(fr, t_rel)
                if not origin_locked:
                    ok, n = vision.lock_origin(fr, now)
                    if ok:
                        origin_locked = True
                        last_usable_t = now
                        save_reference_frame(fr, out)
                        note(f"wall_hover: t0 reference on {n} features (WAITING_FOR_REFERENCE -> ready)")
                        if want_fly:
                            if not arm_motors(drone, msvcrt):
                                reason = "stop"
                                break
                            drone.armed = True
                            armed = True
                            lifted = False
                            lift_t = None
                            phase = "takeoff"
                            end_mono = now + CLIMB_GIVE_UP + ALT_LOCK_GIVE_UP_S + secs
                            note("wall_hover: armed after valid reference — TAKEOFF")
                        else:
                            armed = False
                            lifted = True
                            lift_t = now
                            phase = "hold"
                    elif t_rel >= REF_ACQUIRE_TIMEOUT_S:
                        reason = f"no usable reference in {REF_ACQUIRE_TIMEOUT_S:.0f}s (features={n})"
                        break
                elif origin_locked:
                    vision.submit(fr, now)

            # Frozen / missing camera before origin — still tick safety
            if not origin_locked:
                phase = "wait_ref"
                if want_fly:
                    with drone.lock:
                        drone.sticks.update(roll=128, pitch=128, thr=128, yaw=128)
                        if hasattr(drone, "note_stick_request"):
                            drone.note_stick_request()
                if t_rel >= REF_ACQUIRE_TIMEOUT_S:
                    reason = f"no usable reference in {REF_ACQUIRE_TIMEOUT_S:.0f}s"
                _log_row(
                    log, t_rel, phase, False, 0, 0, 1, 0, 0, ctrl, armed, None, 0,
                    0, int(ctrl.pitch_bias), 0, {}, now, vision, None, 0, 0, dt_loop, drone,
                )
                continue

            # --- consume at most one new measurement ---
            snap = vision.take_new()
            m_ok = False
            m = dict(ok=False, x=0.0, y=0.0, s=1.0, n=0)
            info = dict(vx=0.0, vy=0.0, vs=0.0, trim_r=ctrl.trim[0], trim_p=ctrl.trim[1], trim_t=ctrl.trim[2], roll_push=0.0)
            roll = 0
            pitch = int(ctrl.pitch_bias)
            thr = 0
            meas = None

            if snap is not None:
                meas = snap.measurement
                dt_meas = (
                    (meas.capture_t - last_meas_capture_t)
                    if last_meas_capture_t is not None
                    else dt_loop
                )
                last_meas_capture_t = meas.capture_t
                if meas.usable_for_absolute_pd(now, MEASUREMENT_STALE_MS):
                    m_ok = True
                    last_usable_t = now
                    m = dict(ok=True, x=meas.x, y=meas.y - y_baseline, s=meas.s, n=meas.n)
                    x_cmd = m["x"]
                    y_cmd = 0.0 if ignore_y else m["y"]
                    (roll, pitch, thr), info = ctrl.step(
                        x_cmd,
                        y_cmd,
                        m["s"],
                        max(0.02, dt_meas),
                        learn_trim=bool(persist_trim and confirmed_hover and alt_locked),
                        scale_weight=float(meas.conf_s),
                    )
                    if ignore_y:
                        bias = int(ctrl.pitch_bias)
                        pitch_corr = pitch - bias
                        roll = int(max(-TAKEOFF_ROLL_LIMIT, min(TAKEOFF_ROLL_LIMIT, int(roll * TAKEOFF_ROLL_GAIN))))
                        pitch = int(max(-90, min(90, bias + pitch_corr * TAKEOFF_PITCH_GAIN)))
                elif meas.valid and meas.pose_mode == PoseMode.RELATIVE:
                    # Relative-only: do not feed absolute PD
                    ctrl.reset_motion()
                else:
                    ctrl.reset_motion()

            # Worker crash
            if not vision.worker_ok():
                reason = f"vision worker failed: {vision._error}"
                break

            # Time-based usable-measurement watchdog (independent of camera / enum)
            if last_usable_t is not None and armed:
                if now - last_usable_t >= TRACK_LOST_LAND_S:
                    reason = (
                        f"no usable absolute measurement for {TRACK_LOST_LAND_S:.1f}s "
                        f"(camera_age={now - last_frame_t:.2f}s)"
                    )
                    break
            elif origin_locked and armed and last_usable_t is None and t_rel > TRACK_LOST_LAND_S:
                reason = "no usable absolute measurement after origin lock"
                break

            # Climb cue from absolute y when available
            y_cue = float(m["y"]) if m_ok else None
            if armed and not lifted and y_cue is not None:
                if climb_t is None and abs(y_cue) >= Y_CLIMB_PX:
                    climb_t = now
                    ramp = STOP_CLIMB_THR
                    note(
                        f"wall_hover: climb seen at t={t_rel:.2f}s y={y_cue:+.1f} "
                        f"-> cut thr {CLIMB_THR:+d}->{STOP_CLIMB_THR:+d}"
                    )
                if (
                    abs(y_cue) >= LIFT_PX
                    and climb_t is not None
                    and now >= climb_t + STOP_CLIMB_AFTER_S
                ):
                    lifted = True
                    lift_t = now
                    stopping = True
                    hover_thr = FLOAT_THR

            # Altitude lock: need sustained absolute TRACKING, not a still synthetic image
            if (
                origin_locked
                and not alt_locked
                and lifted
                and stopping
                and m_ok
                and snap is not None
                and snap.state == TrackingState.TRACKING
                and abs(info.get("vy", 99)) <= VY_LOCK_THRESH_PX_S
            ):
                hover_streak += 1
            else:
                if not alt_locked:
                    hover_streak = 0

            if (
                not alt_locked
                and lifted
                and stopping
                and hover_streak >= VY_LOCK_STREAK
                and m_ok
            ):
                alt_locked = True
                alt_lock_t = now
                ignore_y = False
                y_baseline = float(m["x"] and m["y"])  # noqa — set from measurement y
                y_baseline = float(m["y"])
                end_mono = now + secs
                if hover_thr is None:
                    hover_thr = FLOAT_THR
                if last_frame is not None:
                    save_reference_frame(last_frame, out)
                note(f"wall_hover: altitude hold enabled at t={t_rel:.2f}s y_baseline={y_baseline:+.1f}")
                phase = "hold"
                hover_streak = 0
            elif (
                lifted
                and not alt_locked
                and lift_t is not None
                and now - lift_t >= ALT_LOCK_GIVE_UP_S
            ):
                reason = f"no calm altitude lock in {ALT_LOCK_GIVE_UP_S:.0f}s after liftoff"
                break

            # Confirmed hover: sustained absolute tracking after alt lock
            if alt_locked and m_ok and snap is not None and snap.state == TrackingState.TRACKING:
                hover_streak += 1
                if hover_streak >= HOVER_CONFIRM_STREAK:
                    confirmed_hover = True
            else:
                if alt_locked:
                    hover_streak = 0
                    confirmed_hover = False

            # Close escalate only on absolute valid scale confidence
            s_now = float(m.get("s", 1.0))
            vs_now = float(info.get("vs", 0.0))
            scale_conf = float(meas.conf_s) if (meas and m_ok) else 0.0
            if m_ok and s_now >= CLOSE_START and scale_conf >= 0.25:
                if close_since is None:
                    close_since = now
                    close_peak_s = s_now
                    close_extra = 0
                    close_relieved = False
                    close_last_step_t = now
                if s_now > close_peak_s:
                    close_peak_s = s_now
                    if close_relieved:
                        close_relieved = False
                if not close_relieved:
                    if s_now <= close_peak_s - CLOSE_SETTLE_DS or vs_now <= CLOSE_VS_RELIEF:
                        close_relieved = True
                    elif close_last_step_t is not None and now - close_last_step_t >= CLOSE_STEP_S:
                        step = TAKEOFF_CLOSE_STEP if ignore_y else CLOSE_STEP
                        close_extra = min(CLOSE_MAX_EXTRA, close_extra + step)
                        close_last_step_t = now
                pitch = int(max(-90, pitch - close_extra))
            else:
                close_since = None
                close_extra = 0
                close_relieved = False

            closing_hard = close_since is not None and not close_relieved
            if closing_hard:
                roll = int(max(-CLOSE_ROLL_LIMIT, min(CLOSE_ROLL_LIMIT, roll)))

            # Thr schedule
            if armed and not lifted:
                if climb_t is None:
                    thr = CLIMB_THR
                    phase = "takeoff_wall" if closing_hard else "takeoff"
                    if t_rel >= CLIMB_GIVE_UP:
                        reason = f"no y-change liftoff in {CLIMB_GIVE_UP:.0f}s"
                        break
                elif now < climb_t + STOP_CLIMB_AFTER_S:
                    thr = ramp
                    phase = "coast_climb"
                else:
                    hover_thr = FLOAT_THR
                    thr = hover_thr
                    stopping = True
                    lifted = True
                    lift_t = now
                    phase = "stop_climb"
            elif armed and lifted and not alt_locked:
                thr = FLOAT_THR if hover_thr is None else hover_thr
                phase = "stop_climb"
            elif armed and alt_locked:
                thr = int(max(-127, min(127, (hover_thr if hover_thr is not None else FLOAT_THR) + thr)))
                phase = "hold"

            if DEBUG_ROLL_ZERO:
                roll = 0

            # Fence only on absolute confirmed tracking
            if alt_locked and m_ok and confirmed_hover:
                fr_reason = fence(dict(ok=True, x=m["x"], y=m["y"], s=m["s"], n=m["n"]), 8)
                if fr_reason:
                    reason = fr_reason
                    break

            req_roll, req_pitch, req_thr = int(roll), int(pitch), int(thr)
            if want_fly:
                with drone.lock:
                    drone.sticks.update(roll=128 + req_roll, pitch=128 + req_pitch, thr=128 + req_thr, yaw=128)
                    if hasattr(drone, "note_stick_request"):
                        drone.note_stick_request()

            _log_row(
                log,
                t_rel,
                phase,
                m_ok,
                m["x"],
                m["y"],
                m["s"],
                m["n"],
                tracker.soft_rekeys + tracker.hard_resets,
                ctrl,
                armed,
                hover_thr,
                close_extra,
                req_roll,
                req_pitch,
                req_thr,
                info,
                now,
                vision,
                snap,
                hover_streak,
                int(confirmed_hover),
                dt_loop,
                drone,
            )

    finally:
        # Land decision already taken; do not postpone on joins / disk / git.
        vision.stop(join_timeout=0.05)
        recorder.stop()
        try:
            log_fp.close()
        except Exception:
            pass

    held = max(0.0, time.monotonic() - alt_lock_t) if alt_lock_t else 0.0
    end_reason = reason or "time is up"
    note(
        f"wall_hover end: {end_reason} | held {held:.1f}s/{secs:.0f}s | "
        f"soft_rekeys {tracker.soft_rekeys} recovered {tracker.recovered_matches} "
        f"confirmed_hover={int(confirmed_hover)} dropped_rec={recorder._dropped} | {out}"
    )
    if persist_trim and confirmed_hover and end_reason == "time is up":
        save_trim(ctrl.trim, source=out)
    else:
        note("wall_hover: trim.json not updated (diagnostic / unconfirmed)")
    # Artifact push after return — never blocks the landing decision above.
    try:
        push_flight_artifacts_to_git(out)
    except Exception as e:
        note(f"artifact push deferred/failed: {e!r}")
    return end_reason, out


def _log_row(
    log,
    t_rel,
    phase,
    m_ok,
    x,
    y,
    s,
    n,
    rekeys,
    ctrl,
    armed,
    hover_thr,
    close_extra,
    req_roll,
    req_pitch,
    req_thr,
    info,
    now,
    vision,
    snap,
    hover_streak,
    confirmed_hover,
    dt_loop,
    drone,
):
    drone_tx = {}
    if hasattr(drone, "tx_lock") and hasattr(drone, "tx_log"):
        with drone.tx_lock:
            tl = dict(drone.tx_log)
        drone_tx = {
            "roll": tl.get("roll", ""),
            "pitch": tl.get("pitch", ""),
            "thr": tl.get("thr", ""),
            "t": f"{tl.get('t_mono', 0):.4f}" if tl.get("t_mono") else "",
            "seq": tl.get("seq", ""),
        }
    meas = snap.measurement if snap else None
    log.writerow(
        [
            f"{t_rel:.2f}",
            phase,
            int(m_ok),
            f"{x:.1f}",
            f"{y:.1f}",
            f"{s:.3f}",
            n,
            rekeys,
            f"{info.get('vx', 0):.1f}",
            f"{info.get('vy', 0):.1f}",
            f"{info.get('vs', 0):.3f}",
            int(phase != "hold"),
            int(armed),
            "" if hover_thr is None else hover_thr,
            close_extra,
            req_roll,
            req_pitch,
            req_thr,
            f"{info.get('trim_r', ctrl.trim[0]):.2f}",
            f"{info.get('trim_p', ctrl.trim[1]):.2f}",
            f"{info.get('trim_t', ctrl.trim[2]):.2f}",
            f"{info.get('roll_push', 0):.1f}",
            meas.frame_id if meas else "",
            meas.measurement_id if meas else "",
            f"{meas.capture_t:.4f}" if meas else "",
            f"{meas.processing_duration_ms:.1f}" if meas else "",
            f"{meas.age_ms(now):.1f}" if meas else "",
            f"{1000.0 * dt_loop:.1f}",
            snap.state.value if snap else "WAITING_FOR_REFERENCE",
            int(m_ok),
            meas.pose_mode.value if meas else "UNKNOWN",
            meas.reference_id if meas else "",
            meas.match_method if meas else "",
            meas.inlier_count if meas else 0,
            f"{meas.spatial_coverage:.4f}" if meas else "",
            f"{meas.reprojection_error:.3f}" if meas and meas.reprojection_error == meas.reprojection_error else "",
            f"{meas.conf_s:.3f}" if meas else "",
            snap.consecutive_failures if snap else 0,
            f"{1000.0 * snap.time_since_last_valid:.1f}" if snap else "",
            req_roll,
            req_pitch,
            req_thr,
            drone_tx.get("roll", ""),
            drone_tx.get("pitch", ""),
            drone_tx.get("thr", ""),
            drone_tx.get("t", ""),
            drone_tx.get("seq", ""),
            snap.ref_change_reason if snap else "",
            snap.state_reason if snap else "",
            int(meas.absolute_to_origin) if meas else 0,
            hover_streak,
            confirmed_hover,
        ]
    )
