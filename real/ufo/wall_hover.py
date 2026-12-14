"""Wall hover (phase 3): lock a front-camera wall reference at takeoff start, hold with clamped PD + trim.

Reference at t=0. Ignore image-y (altitude) through climb/stop-climb until |vy| is nearly zero, then
lock a fresh altitude reference and enable full x/y/s hold.

Match failures stay invalid (no synthetic x=0,y=0,s=1). Vision runs on a worker thread; the
control loop uses a monotonic clock and the latest measurement with an explicit age.
Image scale is monocular and may track distant scenery — see conf_s / documentation in
wall_hover_vision.py. Persistent tracking loss triggers a safe land (not a false hover).

Takeoff: ARM, hold thr CLIMB_THR (+60) until |picture-y| moves; PD pitch/roll active.
On y-move: brief cut to STOP_CLIMB_THR (-20) for STOP_CLIMB_AFTER_S, then FLOAT_THR (+10).
Stay on FLOAT_THR until altitude lock; then thr = hover_thr + PD. Every frame is saved/pushed.
If lateral error is still growing (x and vx same sign), roll push ramps up until the slide reverses, then decays.

Signs (front camera, same as vision_hold / rise10):
  picture right (x > 0)  -> drone drifted left  -> roll right  (+)
  picture down  (y > 0)  -> drone climbed       -> throttle down (-)
  picture grows (s > 1)  -> drone came closer   -> pitch back    (-)
  (scale→distance is approximate; low conf_s means do not trust physical range)

  python wall_hover.py --selftest
  python wall_hover.py --dry 20
  python wall_hover.py --fly 120 --pitch-trim 0
  python wall_hover.py --fly 120 --load-trim
  python wall_hover_replay.py --compare

Trim defaults to zeros for diagnostic flights. Pass --load-trim to restore trim.json.
SPACE = motors off at once; any other key = land.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np

from wall_hover_vision import TrackingState, VisionWorker, ReferenceTracker

HERE = os.path.dirname(os.path.abspath(__file__))
TRIM_PATH = os.path.join(HERE, "trim.json")
DEFAULT_MATCHER = os.path.join(HERE, "wall_flow_v3.py")

# Tracking failure → safe land (flight 153420 had ~1.1s consecutive match loss).
TRACK_LOST_LAND_S = 1.0
MEASUREMENT_STALE_MS = 250.0


class WallHoverControl:
    """u = clamp(Kp*error + Kv*rate + trim + push). Trim integrates residual velocity (anti-drift).

    roll_push: while |x| grows (ex*vx > 0), add restoring stick and raise the roll clamp
    until vx flips; decay when recovering or near center.
    """

    def __init__(
        self,
        kp=0.25,
        kv=0.12,
        kp_y=0.5,
        kv_y=0.2,
        ks=240.0,  # stronger scale → pitch (was 160; 171714 still closed in)
        kvs=14.0,  # stronger scale-rate damping (was 8)
        ki=0.08,
        dead_px=3.0,
        dead_s=0.01,  # react once |s-1| > 1% (was 2%)
        limit=30,
        thr_limit=40,
        trim_limit=30,
        pitch_bias=0.0,  # no constant lean-back (was -30; caused drift away from wall)
        trim=(0.0, 0.0, 0.0),
        roll_limit_max=70,
        roll_push_rate=35.0,
        roll_push_decay=50.0,
    ):
        self.kp, self.kv = kp, kv
        self.kp_y, self.kv_y = kp_y, kv_y
        self.ks, self.kvs = ks, kvs
        self.ki = ki
        self.dead_px, self.dead_s = dead_px, dead_s
        self.limit, self.thr_limit = limit, thr_limit
        self.trim_limit = trim_limit
        self.pitch_bias = float(pitch_bias)
        self.roll_limit_max = float(roll_limit_max)
        self.roll_push_rate = float(roll_push_rate)
        self.roll_push_decay = float(roll_push_decay)
        self.roll_push = 0.0
        self.trim = np.array(trim, dtype=float)  # roll, pitch, thr offsets
        if self.trim.shape != (3,):
            tarr = np.zeros(3)
            tarr[: min(3, len(self.trim))] = self.trim.ravel()[:3]
            self.trim = tarr
        self.prev = None
        self.vel = np.zeros(3)

    @staticmethod
    def _dz(x, dead):
        if abs(x) < dead:
            return 0.0
        return float(x - np.sign(x) * dead)

    def reset_motion(self):
        self.prev = None
        self.vel[:] = 0
        self.roll_push = 0.0

    def step(self, x, y, s, dt, learn_trim=True, scale_weight=1.0):
        """-> (roll, pitch, thr) stick offsets from 128, and a measurement dict.

        learn_trim: False on invalid/unconfirmed measurements (do not write trim).
        scale_weight: 0..1 monocular scale confidence — reduces pitch from s when low.
        """
        cur = np.array([float(x), float(y), float(s)], dtype=float)
        if self.prev is not None and dt > 0.02:
            raw_v = (cur - self.prev) / dt
            # scale channel of prev/cur is absolute scale, rate is d(s)/dt
            self.vel = 0.6 * self.vel + 0.4 * raw_v
        self.prev = cur

        ex = self._dz(x, self.dead_px)
        ey = self._dz(y, self.dead_px)
        es = self._dz(s - 1.0, self.dead_s) * float(np.clip(scale_weight, 0.0, 1.0))
        vx, vy, vs = self.vel

        if dt > 0:
            if learn_trim:
                # Integrate residual image velocity into trim (same idea as vision_hold).
                self.trim += self.ki * np.array([vx, -20.0 * vs, -vy]) * dt
                self.trim = np.clip(self.trim, -self.trim_limit, self.trim_limit)

            # Lateral slide still getting worse -> ramp extra restoring roll until vx flips.
            losing = abs(ex) > self.dead_px and ex * vx > 0.0
            max_push = max(0.0, self.roll_limit_max - self.limit)
            if losing:
                self.roll_push = min(max_push, self.roll_push + self.roll_push_rate * dt)
            else:
                self.roll_push = max(0.0, self.roll_push - self.roll_push_decay * dt)

        def clamp(v, lim):
            return int(max(-lim, min(lim, v)))

        raw_roll = self.kp * ex + self.kv * vx + self.trim[0]
        if self.roll_push > 0.0 and abs(ex) > self.dead_px:
            raw_roll += math.copysign(self.roll_push, ex)
        roll = clamp(raw_roll, self.limit + self.roll_push)
        thr = clamp(-(self.kp_y * ey + self.kv_y * vy) + self.trim[2], self.thr_limit)
        pitch = clamp(
            self.pitch_bias - (self.ks * es + self.kvs * vs) + self.trim[1],
            max(self.limit, 90),
        )
        return (roll, pitch, thr), dict(
            x=float(x),
            y=float(y),
            s=float(s),
            vx=float(vx),
            vy=float(vy),
            vs=float(vs),
            trim_r=float(self.trim[0]),
            trim_p=float(self.trim[1]),
            trim_t=float(self.trim[2]),
            roll_push=float(self.roll_push),
            roll=roll,
            pitch=pitch,
            thr=thr,
        )



def load_trim(path=TRIM_PATH):
    if not os.path.exists(path):
        return (0.0, 0.0, 0.0)
    try:
        data = json.load(open(path))
        t = data.get("trim", [0, 0])
        out = [0.0, 0.0, 0.0]
        for i, v in enumerate(t[:3]):
            out[i] = float(v)
        return tuple(out)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return (0.0, 0.0, 0.0)


def save_trim(trim, path=TRIM_PATH, source="wall_hover"):
    payload = {
        "trim": [float(trim[0]), float(trim[1])]
        + ([float(trim[2])] if len(trim) > 2 and abs(trim[2]) > 1e-6 else []),
        "from": source,
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json.dump(payload, open(path, "w"), indent=2)
    note(f"saved trim {payload['trim']} -> {path}")


def default_flight_trim(load=False):
    """Diagnostic flights start at zero trim unless --load-trim / load=True."""
    return load_trim() if load else (0.0, 0.0, 0.0)


def _results_day_dir(out_dir):
    name = os.path.basename(out_dir)
    day = name[:8] if len(name) >= 8 else time.strftime("%Y%m%d")
    dst_dir = os.path.join(HERE, "results", day)
    os.makedirs(dst_dir, exist_ok=True)
    return name, day, dst_dir


def save_reference_frame(frame, out_dir):
    """Write the lock frame under the flight folder and under results/<day>/."""
    import shutil

    local = os.path.join(out_dir, "reference.jpg")
    cv2.imwrite(local, frame)
    name, _day, dst_dir = _results_day_dir(out_dir)
    shared = os.path.join(dst_dir, name + "-reference.jpg")
    shutil.copy2(local, shared)
    note(f"reference saved: {local} and {shared}")
    return local, shared


def save_flow_frame(frame, frames_dir, index, t_sec):
    """Save one frame that wall_flow / the matcher receives (resized JPEG)."""
    os.makedirs(frames_dir, exist_ok=True)
    path = os.path.join(frames_dir, f"{index:05d}_t{t_sec:07.2f}.jpg")
    small = frame
    if frame.shape[1] != 320 or frame.shape[0] != 240:
        small = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, small, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return path


def share_flow_frames(out_dir):
    """Copy flights/<run>/frames into results/<day>/<run>-frames/ for git sharing."""
    import shutil

    src = os.path.join(out_dir, "frames")
    if not os.path.isdir(src):
        return None
    name, _day, dst_dir = _results_day_dir(out_dir)
    shared = os.path.join(dst_dir, name + "-frames")
    if os.path.isdir(shared):
        shutil.rmtree(shared)
    shutil.copytree(src, shared)
    n = len([f for f in os.listdir(shared) if f.lower().endswith(".jpg")])
    note(f"flow frames shared: {n} jpgs -> {shared}")
    return shared


def push_flight_artifacts_to_git(out_dir):
    """Commit and push reference + wall_flow frames under results/<day>/ for this run."""
    import subprocess

    name, day, _dst = _results_day_dir(out_dir)
    share_flow_frames(out_dir)
    rel_day = os.path.join("real", "ufo", "results", day)
    repo = os.path.dirname(os.path.dirname(HERE))  # cave-drone-gz root
    abs_day = os.path.join(repo, rel_day)
    if not os.path.isdir(abs_day):
        note(f"skip git push: no results dir {abs_day}")
        return False
    # Only add this run's shared files (reference + frames folder).
    paths = []
    ref_rel = os.path.join(rel_day, name + "-reference.jpg")
    frames_rel = os.path.join(rel_day, name + "-frames")
    if os.path.exists(os.path.join(repo, ref_rel)):
        paths.append(ref_rel)
    if os.path.isdir(os.path.join(repo, frames_rel)):
        paths.append(frames_rel)
    if not paths:
        note("skip git push: no reference/frames to share")
        return False
    try:
        add = ["git", "add", "--"] + paths
        r = subprocess.run(add, cwd=repo, capture_output=True, text=True)
        if r.returncode != 0:
            note("git add failed: " + ((r.stderr or r.stdout or "").strip()))
            return False
        r = subprocess.run(
            ["git", "commit", "-q", "-m", "Wall hover frames " + name],
            cwd=repo,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            blob = (r.stdout or "") + (r.stderr or "")
            if "nothing to commit" in blob:
                note("git: nothing new to commit for frames/reference")
                return False
            note("git commit failed: " + (blob.strip() or str(r.returncode)))
            return False
        r = subprocess.run(["git", "push", "-q"], cwd=repo, capture_output=True, text=True)
        if r.returncode != 0:
            note(
                "git push failed (often no internet on drone WiFi). "
                "Frames are local under flights/ and results/; ufo_session pushes after home WiFi. "
                + ((r.stderr or r.stdout or "").strip())
            )
            return False
        note(f"pushed to git: {', '.join(paths)}")
        return True
    except OSError as e:
        note(f"git push error: {e}")
        return False


def note(msg):
    print(msg)
    with open(os.path.join(HERE, "wall_hover_last.txt"), "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def die(msg):
    note("STOP: " + msg)
    sys.exit(1)


def wait_frame(video, secs=8):
    t = time.time()
    while video.frame is None and time.time() - t < secs:
        time.sleep(0.1)
    return video.frame is not None


def make_anchor(matcher_path):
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
    rise = PluginRise(matcher_path, **gains)
    return Anchor(rise), rise


def fence(m, min_ok):
    if abs(m["x"]) > 100:
        return f"slid sideways {m['x']:+.0f} px"
    if abs(m["y"]) > 100:
        return f"height changed {m['y']:+.0f} px"
    if m["n"] >= 2 * min_ok and m["s"] > 1.25:
        return f"got closer (x{m['s']:.2f})"
    if m["n"] >= 2 * min_ok and m["s"] < 0.75:
        return f"backed off (x{m['s']:.2f})"
    return None


# Armed: hardcode thr until picture-y moves, brief stop cut, then float for wall pitch.
# Altitude (y) stays ignored until climb is stopped AND |vy| is nearly calm, then re-lock.
CLIMB_THR = 60  # hold this until y moves (positive = above stick center)
CLIMB_GIVE_UP = 25.0  # abort if no picture-y in this many seconds
Y_CLIMB_PX = 10  # |picture-y| vs t0/live this far => climb started (sign can flip)
LIFT_PX = 20  # stronger |y| move => definitely left the floor
STOP_CLIMB_AFTER_S = 0.5  # how long to hold the thr cut after y-change
STOP_CLIMB_THR = -20  # brief cut only — kill rise; -40 was too hard (far drift + rekeys in cut)
FLOAT_THR = 10  # after cut: enough gas for +pitch to push toward wall without full climb
VY_LOCK_THRESH_PX_S = 12.0  # |vy_ema| must stay at/below this to enable y
VY_LOCK_STREAK = 4  # consecutive calm samples before altitude re-lock (~0.3–0.5 s)
ALT_LOCK_GIVE_UP_S = 8.0  # after stop-climb, abort if never calm enough to lock y
# Closing on the wall (s grows): escalate pitch-back until scale really moves away
# (same idea as thr until y moves / roll_push until vx flips) — not a soft time cap only.
CLOSE_START = 1.05  # begin push-back once picture is ~5% larger than ref
CLOSE_STEP = 4  # extra pitch-back units per step (negative pitch = lean back)
CLOSE_STEP_S = 0.12
CLOSE_MAX_EXTRA = 85  # cap on top of PD pitch when closing
CLOSE_SETTLE_DS = 0.04  # s must fall this far from peak = real push-back working
CLOSE_VS_RELIEF = -0.08  # or scale rate clearly shrinking
# During takeoff (ignore_y): keep pitch aggressive; do NOT slam roll (100428: roll +70
# with x→+54 while pitch already −90 and thr low — sideways thrash into the wall).
TAKEOFF_ROLL_GAIN = 1.0  # was 2.0 — lateral 2× was overpowering
TAKEOFF_PITCH_GAIN = 2.0  # multiply PD pitch correction beyond pitch_bias (s channel)
TAKEOFF_ROLL_LIMIT = 35  # was 70
CLOSE_ROLL_LIMIT = 12  # while closing hard: almost no roll — pitch owns the wall fight
TAKEOFF_CLOSE_STEP = 8  # faster pitch-back steps while still ignoring y
DEBUG_ROLL_ZERO = False  # debug: set True to force roll stick to 0 always


def frame_to_frame_shift(rise, prev_gray, frame):
    """Measure (tx, ty, s, n) of prev_gray -> frame using the same matcher as hold."""
    if prev_gray is None:
        return None
    old = rise.ref
    rise.ref = prev_gray
    try:
        p, _g = rise.measure(frame)
    finally:
        rise.ref = old
    return p


def arm_motors(drone, msvcrt):
    """Throttle gesture that starts motors without the takeoff program.

    Same idea as ref_hover (0 → full-up blip → settle), but we finish at thr=128 (stick
    center), not thr=0. Leaving absolute 0 (= −128 from center) for 1.5 s after a +127
    spike looked like it could trip throttle protection and then refuse to climb.
    -> False if a key stopped it (motors are then cut).
    """
    note("wall_hover: ARM by the code (throttle 0, 255, 128)")
    # absolute stick bytes 0..255 (center 128). Not the ±127 offsets used after liftoff.
    for thr_arm, secs_arm in ((0, 1.0), (255, 0.35), (128, 1.0)):
        with drone.lock:
            drone.active = True
            drone.sticks.update(roll=128, pitch=128, yaw=128, thr=thr_arm)
        t = time.time()
        while time.time() - t < secs_arm:
            if msvcrt is not None and msvcrt.kbhit():
                msvcrt.getch()
                drone.emergency()
                time.sleep(1.6)
                return False
            time.sleep(0.02)
    return True


def run_loop(
    drone,
    video,
    secs,
    ctrl,
    matcher_path,
    msvcrt,
    settle=3.0,
    fly=True,
    persist_trim=False,
):
    """Lock wall ref at first frame; ignore y until stop-climb and |vy| calm; re-lock; hold.

    `settle` is kept as CLI compatibility but ignored.
    Fly: ARM, hold CLIMB_THR until picture y moves; cut STOP_CLIMB_THR for
    STOP_CLIMB_AFTER_S, then FLOAT_THR until alt lock; lock y when |vy_ema| calm.
    persist_trim: if False (default diagnostic), do not write trim.json.
    """
    del settle  # altitude lock is vy-calm based; argument retained for callers
    out = os.path.join(HERE, "flights", time.strftime("%Y%m%d-%H%M%S") + "-wallhover")
    os.makedirs(out)
    log = csv.writer(open(os.path.join(out, "log.csv"), "w", newline=""))
    log.writerow(
        (
            "t phase ok x y s n rekeys "
            "vx vy vs ignore_y armed hover_thr close_extra "
            "roll pitch thr trim_r trim_p trim_t roll_push "
            "frame_id frame_capture_time frame_processing_start frame_processing_end "
            "processing_duration_ms measurement_age_ms control_loop_dt_ms "
            "tracking_state measurement_valid reference_id reference_age_ms "
            "match_method inlier_count spatial_coverage reprojection_error "
            "scale_confidence conf_x conf_y conf_track "
            "consecutive_tracking_failures time_since_last_valid_match "
            "requested_roll requested_pitch requested_throttle "
            "last_transmitted_roll last_transmitted_pitch last_transmitted_throttle "
            "command_transmission_timestamp "
            "reason_for_reference_change reason_for_state_transition "
            "absolute_to_origin"
        ).split()
    )
    vw = cv2.VideoWriter(
        os.path.join(out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240)
    )
    frames_dir = os.path.join(out, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    frame_i = 0

    armed = bool(getattr(drone, "armed", False))
    if fly:
        if not armed:
            if not arm_motors(drone, msvcrt):
                vw.release()
                return "stop", out
            drone.armed = True
            armed = True
    else:
        armed = False  # dry run: never thr-ramp

    # Keep PluginRise only for climb t0 |y| cue against frozen lift_ref.
    anchor, rise = make_anchor(matcher_path)
    tracker = ReferenceTracker(matcher_path)
    vision = VisionWorker(tracker)
    vision.start()

    note(
        f"wall_hover: matcher={os.path.basename(matcher_path)} trim={ctrl.trim.tolist()} "
        f"pitch_bias={ctrl.pitch_bias:+.0f} armed={int(armed)} persist_trim={int(persist_trim)} | "
        f"ref at t=0; thr {CLIMB_THR:+d} until |y|>={Y_CLIMB_PX:.0f}px (PD pitch on), "
        f"cut thr {STOP_CLIMB_THR:+d} for {STOP_CLIMB_AFTER_S:.1f}s, then FLOAT_THR {FLOAT_THR:+d}; "
        f"alt lock when |vy|<={VY_LOCK_THRESH_PX_S:.0f} for {VY_LOCK_STREAK} frames "
        f"(requires valid tracking); close escalate if s>={CLOSE_START:.2f}; "
        f"land if tracking LOST >={TRACK_LOST_LAND_S:.1f}s"
        f"{'; DEBUG roll=0' if DEBUG_ROLL_ZERO else ''}"
    )
    t0_wall = time.time()
    t0_mono = time.monotonic()

    last, last_t_mono, reason = None, time.monotonic(), None
    alt_locked = False  # False until stop-climb and calm |vy| re-lock (full x/y/s)
    alt_lock_t = None
    confirmed_hover = False
    end_mono = t0_mono + (CLIMB_GIVE_UP if armed else 0) + ALT_LOCK_GIVE_UP_S + secs
    ctrl.reset_motion()

    ramp = 0
    hover_thr = None  # set after climb cut → FLOAT_THR; None until then
    lifted = not armed  # dry / already-up: skip climb wait
    lift_t = t0_wall if not armed else None
    lift_ref = None  # frozen t0 gray for liftoff cue
    close_since = None  # when s first exceeded CLOSE_START (for pitch-back ramp)
    close_extra = 0
    close_peak_s = 1.0
    close_relieved = False
    close_last_step_t = None
    thr_hold_wall_noted = False
    prev_gray = None
    vy_ema = 0.0
    vy_streak = 0
    climb_t = None  # when picture-y climb first seen
    stopping = False
    lost_since = None
    tx_roll = tx_pitch = tx_thr = 0
    tx_time = ""
    origin_locked = False

    try:
      while time.monotonic() < end_mono and reason is None:
        if msvcrt is not None and msvcrt.kbhit():
            if msvcrt.getch() == b" ":
                if fly:
                    drone.emergency()
                note("SPACE: motors off")
                time.sleep(1.6)
                reason = "stop"
                break
            reason = "key: land"
            break

        fr = video.frame
        if fr is None or fr is last:
            time.sleep(0.001)
            continue
        capture_mono = time.monotonic()
        dt = capture_mono - last_t_mono
        last, last_t_mono = fr, capture_mono
        t_rel = capture_mono - t0_mono
        now = time.time()  # wall clock for legacy climb timing notes
        vw.write(cv2.resize(fr, (320, 240)))

        frame_i += 1
        save_flow_frame(fr, frames_dir, frame_i, t_rel)
        vision.submit(fr, capture_mono)

        roll = thr = 0
        pitch = int(ctrl.pitch_bias)
        m = dict(ok=False, x=0.0, y=0.0, s=1.0, n=0)
        info = dict(
            vx=0.0,
            vy=0.0,
            vs=0.0,
            trim_r=ctrl.trim[0],
            trim_p=ctrl.trim[1],
            trim_t=ctrl.trim[2],
            roll_push=0.0,
        )
        ignore_y = not alt_locked
        meas_meta = dict(
            frame_id=frame_i,
            frame_capture_time=f"{capture_mono:.4f}",
            frame_processing_start="",
            frame_processing_end="",
            processing_duration_ms="",
            measurement_age_ms="",
            tracking_state=TrackingState.LOST.value,
            measurement_valid=0,
            reference_id="",
            reference_age_ms="",
            match_method="",
            inlier_count=0,
            spatial_coverage="",
            reprojection_error="",
            scale_confidence="",
            conf_x="",
            conf_y="",
            conf_track="",
            consecutive_tracking_failures=0,
            time_since_last_valid_match="",
            reason_for_reference_change="",
            reason_for_state_transition="",
            absolute_to_origin=0,
        )

        # First usable frame: lock origin reference at t≈0 (no synthetic later).
        if not origin_locked:
            n0 = vision.lock_origin(fr, capture_mono)
            if n0 < 15:
                note(f"wall_hover: t0 ref weak ({n0} points); keep trying")
            else:
                origin_locked = True
                lift_ref = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).copy()
                # Keep rise.ref for climb t0 measure path
                rise.ref = lift_ref
                save_reference_frame(fr, out)
                note(
                    f"wall_hover: t0 reference on {n0} points "
                    f"(ignore y until stop-climb and |vy|<={VY_LOCK_THRESH_PX_S:.0f}; "
                    f"invalid matches stay invalid)"
                )

        phase = "hold" if alt_locked else ("takeoff" if origin_locked else "wait_ref")

        snap = vision.latest()
        valid_obs = False
        if snap is not None:
            mm = snap.measurement
            age_ms = mm.age_ms(capture_mono)
            meas_meta.update(
                frame_id=mm.frame_id or frame_i,
                frame_capture_time=f"{mm.capture_t:.4f}",
                frame_processing_start=f"{mm.process_start:.4f}",
                frame_processing_end=f"{mm.process_end:.4f}",
                processing_duration_ms=f"{mm.processing_duration_ms:.1f}",
                measurement_age_ms=f"{age_ms:.1f}",
                tracking_state=snap.state.value,
                measurement_valid=int(mm.valid and age_ms <= MEASUREMENT_STALE_MS),
                reference_id=mm.reference_id,
                reference_age_ms=f"{mm.reference_age_ms:.1f}",
                match_method=mm.match_method,
                inlier_count=mm.inlier_count,
                spatial_coverage=f"{mm.spatial_coverage:.4f}",
                reprojection_error=(
                    f"{mm.reprojection_error:.3f}"
                    if mm.reprojection_error == mm.reprojection_error
                    else ""
                ),
                scale_confidence=f"{mm.conf_s:.3f}",
                conf_x=f"{mm.conf_x:.3f}",
                conf_y=f"{mm.conf_y:.3f}",
                conf_track=f"{mm.conf_track:.3f}",
                consecutive_tracking_failures=snap.consecutive_failures,
                time_since_last_valid_match=f"{1000.0 * snap.time_since_last_valid:.1f}",
                reason_for_reference_change=snap.ref_change_reason,
                reason_for_state_transition=snap.state_reason,
                absolute_to_origin=int(mm.absolute_to_origin),
            )
            m = dict(
                ok=bool(mm.valid and age_ms <= MEASUREMENT_STALE_MS),
                x=float(mm.x),
                y=float(mm.y),
                s=float(mm.s),
                n=int(mm.n),
            )
            valid_obs = m["ok"]
            if snap.state == TrackingState.LOST:
                if lost_since is None:
                    lost_since = capture_mono
                elif capture_mono - lost_since >= TRACK_LOST_LAND_S and armed:
                    reason = (
                        f"tracking LOST for {TRACK_LOST_LAND_S:.1f}s "
                        f"(consecutive_fails={snap.consecutive_failures})"
                    )
            else:
                lost_since = None

            if valid_obs:
                x_cmd = m["x"]
                y_cmd = 0.0 if ignore_y else m["y"]
                s_cmd = m["s"]
                (roll, pitch, thr), info = ctrl.step(
                    x_cmd,
                    y_cmd,
                    s_cmd,
                    dt,
                    learn_trim=bool(alt_locked and confirmed_hover and persist_trim),
                    scale_weight=float(mm.conf_s),
                )
                if ignore_y:
                    bias = int(ctrl.pitch_bias)
                    pitch_corr = pitch - bias
                    roll = int(
                        max(
                            -TAKEOFF_ROLL_LIMIT,
                            min(TAKEOFF_ROLL_LIMIT, int(roll * TAKEOFF_ROLL_GAIN)),
                        )
                    )
                    pitch = int(max(-90, min(90, bias + pitch_corr * TAKEOFF_PITCH_GAIN)))
                if alt_locked and mm.absolute_to_origin and mm.conf_track >= 0.45:
                    reason = fence(
                        dict(ok=True, x=m["x"], y=m["y"], s=m["s"], n=m["n"]),
                        8,
                    )
            else:
                # Invalid: hold attitude bias only — do not pretend error is zero.
                ctrl.reset_motion()
                roll = 0
                pitch = int(ctrl.pitch_bias)
                thr = 0

        # Frame-to-frame vertical rate — calm lock after stop-climb (not the climb trigger).
        p_ff = frame_to_frame_shift(rise, prev_gray, fr) if dt > 0.02 else None
        if (
            valid_obs
            and p_ff is not None
            and p_ff[3] >= getattr(rise, "min_ok", 8)
            and dt > 0.02
        ):
            vy_ff = p_ff[1] / dt
            vy_ema = 0.6 * vy_ema + 0.4 * vy_ff if climb_t is not None else vy_ff
            if lifted and abs(vy_ema) <= VY_LOCK_THRESH_PX_S:
                vy_streak += 1
            else:
                vy_streak = 0
        else:
            # Do not accumulate "calm" streak on invalid / missing tracking.
            if not valid_obs:
                vy_streak = 0
            elif p_ff is not None and p_ff[3] >= 4 and dt > 0.02:
                rough = p_ff[1] / dt
                if abs(rough) > 2 * VY_LOCK_THRESH_PX_S:
                    vy_streak = 0
                    vy_ema = 0.6 * vy_ema + 0.4 * rough
        prev_gray = rise._gray(fr) if hasattr(rise, "_gray") else cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)

        # Climb / liftoff: |picture-y| from frozen t0 OR live valid match.
        y_t0 = None
        y_live = float(m["y"]) if valid_obs else None
        if armed and not lifted and lift_ref is not None and dt > 0.02:
            old_ref = rise.ref
            rise.ref = lift_ref
            try:
                p_lift, _ = rise.measure(fr)
            finally:
                rise.ref = old_ref
            if p_lift is not None and p_lift[3] >= getattr(rise, "min_ok", 8):
                y_t0 = float(p_lift[1])
        y_cands = [y for y in (y_t0, y_live) if y is not None]
        y_cue = max(y_cands, key=abs) if y_cands else None
        if armed and not lifted and y_cue is not None:
            if climb_t is None and abs(y_cue) >= Y_CLIMB_PX:
                climb_t = capture_mono
                # Drop gas immediately — coast at +40 was thrusting into the wall.
                ramp = STOP_CLIMB_THR
                src = (
                    "t0"
                    if (y_t0 is not None and abs(y_t0) >= Y_CLIMB_PX)
                    else "live"
                )
                note(
                    f"wall_hover: climb seen at t={t_rel:.2f}s "
                    f"(y={y_cue:+.1f} px via {src}) -> cut thr {CLIMB_THR:+d}->{STOP_CLIMB_THR:+d} "
                    f"for {STOP_CLIMB_AFTER_S:.1f}s, then FLOAT_THR {FLOAT_THR:+d}"
                )
            if (
                abs(y_cue) >= LIFT_PX
                and climb_t is not None
                and capture_mono >= climb_t + STOP_CLIMB_AFTER_S
            ):
                lifted = True
                lift_t = capture_mono
                stopping = True
                hover_thr = FLOAT_THR
                note(
                    f"wall_hover: liftoff at t={t_rel:.2f}s (y={y_cue:+.1f} px, "
                    f"hover_thr={hover_thr:+d})"
                )

        # Enable y only after climb stopped, valid tracking, and calm |vy| — not after a zeroed rekey.
        if (
            origin_locked
            and not alt_locked
            and lifted
            and stopping
            and valid_obs
            and vy_streak >= VY_LOCK_STREAK
            and abs(vy_ema) <= VY_LOCK_THRESH_PX_S
            and snap is not None
            and snap.state == TrackingState.TRACKING
        ):
            n1 = int(m.get("n") or 0)
            ctrl.reset_motion()
            if n1 < 15:
                note(f"wall_hover: calm but tracking thin ({n1} points); keep waiting")
                vy_streak = 0
            else:
                alt_locked = True
                alt_lock_t = capture_mono
                confirmed_hover = False  # becomes True only after sustained valid TRACKING
                end_mono = capture_mono + secs
                if armed and hover_thr is None:
                    hover_thr = FLOAT_THR
                save_reference_frame(fr, out)
                note(
                    f"wall_hover: altitude hold enabled at t={t_rel:.2f}s on {n1} points "
                    f"(y enabled, vy_ema={vy_ema:+.1f} px/s, streak={vy_streak}, "
                    f"state={snap.state.value}"
                    f"{f', hover_thr={hover_thr:+d}' if armed else ''})"
                )
                phase = "hold"
                ignore_y = False
        elif (
            lifted
            and not alt_locked
            and lift_t is not None
            and capture_mono - lift_t >= ALT_LOCK_GIVE_UP_S
        ):
            reason = (
                f"no calm altitude lock in {ALT_LOCK_GIVE_UP_S:.0f}s after liftoff "
                f"(stopping={int(stopping)} vy_ema={vy_ema:+.1f} px/s streak={vy_streak} "
                f"valid={int(valid_obs)})"
            )

        if alt_locked and valid_obs and snap is not None and snap.state == TrackingState.TRACKING:
            # Sustained valid tracking — not "still image after synthetic rekey"
            if abs(info.get("vx", 0)) < 30 and abs(info.get("vy", 0)) < 30:
                confirmed_hover = True

        # Closing on the wall: escalate pitch-back only on valid scale with some confidence.
        s_now = float(m.get("s", 1.0))
        vs_now = float(info.get("vs", 0.0))
        try:
            scale_conf = float(meas_meta["scale_confidence"]) if meas_meta["scale_confidence"] != "" else 0.0
        except (TypeError, ValueError, KeyError):
            scale_conf = 0.0
        if m.get("ok") and s_now >= CLOSE_START and scale_conf >= 0.25:
            if close_since is None:
                close_since = capture_mono
                close_peak_s = s_now
                close_extra = 0
                close_relieved = False
                close_last_step_t = capture_mono
                thr_hold_wall_noted = False
                note(
                    f"wall_hover: closing s={s_now:.3f} at t={t_rel:.2f}s "
                    f"(ignore_y={int(ignore_y)}) -> escalate pitch-back; hold thr ramp"
                )
            if s_now > close_peak_s:
                close_peak_s = s_now
                if close_relieved:
                    close_relieved = False
                    thr_hold_wall_noted = False
                    note(
                        f"wall_hover: closing again s={s_now:.3f} at t={t_rel:.2f}s "
                        f"-> resume pitch-back escalate (extra={close_extra})"
                    )
            if not close_relieved:
                relieved = (
                    s_now <= close_peak_s - CLOSE_SETTLE_DS
                    or vs_now <= CLOSE_VS_RELIEF
                )
                if relieved:
                    close_relieved = True
                    note(
                        f"wall_hover: close relief at t={t_rel:.2f}s "
                        f"(s={s_now:.3f} peak={close_peak_s:.3f} vs={vs_now:+.3f} "
                        f"extra={close_extra}) -> hold push; thr ramp may resume"
                    )
                elif close_last_step_t is not None and capture_mono - close_last_step_t >= CLOSE_STEP_S:
                    step = TAKEOFF_CLOSE_STEP if ignore_y else CLOSE_STEP
                    prev_extra = close_extra
                    close_extra = min(CLOSE_MAX_EXTRA, close_extra + step)
                    close_last_step_t = now
                    if close_extra != prev_extra:
                        note(
                            f"wall_hover: close push {prev_extra} -> {close_extra} "
                            f"at t={t_rel:.2f}s (awaiting scale relief, s={s_now:.3f})"
                        )
            pitch = int(max(-90, pitch - close_extra))
        else:
            if close_since is not None:
                note(
                    f"wall_hover: close cleared at t={t_rel:.2f}s "
                    f"(s={m.get('s', 1):.3f} extra={close_extra})"
                )
            close_since = None
            close_extra = 0
            close_peak_s = 1.0
            close_relieved = False
            close_last_step_t = None
            thr_hold_wall_noted = False

        closing_hard = close_since is not None and not close_relieved
        if closing_hard:
            # Cap roll while closing so pitch can own wall distance (incl. takeoff).
            prev_roll = roll
            roll = int(max(-CLOSE_ROLL_LIMIT, min(CLOSE_ROLL_LIMIT, roll)))
            if abs(prev_roll) > CLOSE_ROLL_LIMIT and abs(prev_roll - roll) >= 5:
                note(
                    f"wall_hover: roll cap {prev_roll:+d}->{roll:+d} while closing "
                    f"s={s_now:.3f} at t={t_rel:.2f}s"
                )

        if armed and not lifted:
            # Hardcoded CLIMB_THR until y moves; coast; then stop-climb.
            if climb_t is None:
                ramp = CLIMB_THR
                thr = CLIMB_THR
                phase = "takeoff_wall" if closing_hard else "takeoff"
                if closing_hard:
                    end_mono = max(end_mono, capture_mono + 2.0)
                    if not thr_hold_wall_noted:
                        note(
                            f"wall_hover: thr hold at {thr:+d} for wall close "
                            f"s={s_now:.3f} at t={t_rel:.2f}s"
                        )
                        thr_hold_wall_noted = True
                if t_rel >= CLIMB_GIVE_UP:
                    reason = (
                        f"no y-change liftoff in {CLIMB_GIVE_UP:.0f}s "
                        f"(thr held at {CLIMB_THR:+d})"
                    )
            elif capture_mono < climb_t + STOP_CLIMB_AFTER_S:
                thr = ramp  # STOP_CLIMB_THR — brief cut only
                phase = "coast_climb"
            else:
                hover_thr = FLOAT_THR
                if not stopping:
                    note(
                        f"wall_hover: stop-climb at t={t_rel:.2f}s "
                        f"({STOP_CLIMB_AFTER_S:.1f}s cut done -> FLOAT_THR {FLOAT_THR:+d} "
                        f"for wall pitch)"
                    )
                stopping = True
                thr = hover_thr
                lifted = True
                lift_t = capture_mono
                phase = "stop_climb"
        elif armed and lifted and not alt_locked:
            thr = FLOAT_THR if hover_thr is None else hover_thr
            if stopping:
                phase = "stop_climb"
        elif armed and alt_locked:
            thr = int(max(-127, min(127, (hover_thr if hover_thr is not None else FLOAT_THR) + thr)))

        if DEBUG_ROLL_ZERO:
            roll = 0

        req_roll, req_pitch, req_thr = int(roll), int(pitch), int(thr)
        soft_rekeys = tracker.soft_rekeys
        hard_resets = tracker.hard_resets

        log.writerow(
            [
                f"{t_rel:.2f}",
                phase,
                int(m["ok"]),
                f"{m['x']:.1f}",
                f"{m['y']:.1f}",
                f"{m['s']:.3f}",
                m["n"],
                soft_rekeys + hard_resets,
                f"{info.get('vx', 0):.1f}",
                f"{info.get('vy', 0):.1f}",
                f"{info.get('vs', 0):.3f}",
                int(ignore_y),
                int(armed),
                ("" if hover_thr is None else hover_thr) if armed else "",
                close_extra,
                req_roll,
                req_pitch,
                req_thr,
                f"{info.get('trim_r', ctrl.trim[0]):.2f}",
                f"{info.get('trim_p', ctrl.trim[1]):.2f}",
                f"{info.get('trim_t', ctrl.trim[2]):.2f}",
                f"{info.get('roll_push', 0):.1f}",
                meas_meta["frame_id"],
                meas_meta["frame_capture_time"],
                meas_meta["frame_processing_start"],
                meas_meta["frame_processing_end"],
                meas_meta["processing_duration_ms"],
                meas_meta["measurement_age_ms"],
                f"{1000.0 * dt:.1f}",
                meas_meta["tracking_state"],
                meas_meta["measurement_valid"],
                meas_meta["reference_id"],
                meas_meta["reference_age_ms"],
                meas_meta["match_method"],
                meas_meta["inlier_count"],
                meas_meta["spatial_coverage"],
                meas_meta["reprojection_error"],
                meas_meta["scale_confidence"],
                meas_meta["conf_x"],
                meas_meta["conf_y"],
                meas_meta["conf_track"],
                meas_meta["consecutive_tracking_failures"],
                meas_meta["time_since_last_valid_match"],
                req_roll,
                req_pitch,
                req_thr,
                tx_roll,
                tx_pitch,
                tx_thr,
                tx_time,
                meas_meta["reason_for_reference_change"],
                meas_meta["reason_for_state_transition"],
                meas_meta["absolute_to_origin"],
            ]
        )
        if fly:
            with drone.lock:
                drone.sticks.update(
                    roll=128 + req_roll, pitch=128 + req_pitch, thr=128 + req_thr, yaw=128
                )
            # UDP send is best-effort; no transport ACK exists on this link.
            tx_roll, tx_pitch, tx_thr = req_roll, req_pitch, req_thr
            tx_time = f"{time.monotonic():.4f}"
        elif int(t_rel * 5) != int((t_rel - dt) * 5):
            print(
                f"{phase:12} t={t_rel:5.2f} state={meas_meta['tracking_state']} "
                f"ok={m['ok']} x{m['x']:+6.1f} y{m['y']:+6.1f} "
                f"-> roll {req_roll:+3d} pitch {req_pitch:+3d} thr {req_thr:+3d}"
            )

    finally:
        vision.stop()

    vw.release()
    held = max(0.0, time.monotonic() - alt_lock_t) if alt_lock_t else 0.0
    end_reason = reason or "time is up"
    note(
        f"wall_hover end: {end_reason} | held {held:.1f}s/{secs:.0f}s | "
        f"soft_rekeys {tracker.soft_rekeys} hard_resets {tracker.hard_resets} "
        f"recovered {tracker.recovered_matches} confirmed_hover={int(confirmed_hover)} | "
        f"black box: {out}"
    )
    if persist_trim and confirmed_hover and end_reason in ("time is up",):
        save_trim(ctrl.trim, source=out)
    else:
        note("wall_hover: trim.json not updated (diagnostic / unconfirmed hover)")
    note(f"wall_hover: saved {frame_i} frames under {frames_dir}")
    if frame_i > 0 or os.path.exists(os.path.join(out, "reference.jpg")):
        push_flight_artifacts_to_git(out)
    return end_reason, out


def selftest():
    """Synthetic sign check: no drone. Picture motion -> stick directions from WallHoverControl."""
    ctrl = WallHoverControl(trim=(0, 0, 0), pitch_bias=0, ki=0.0)
    cases = [
        ("still", 0, 0, 1.0, lambda r, p, t: abs(r) <= 1 and abs(p) <= 1 and abs(t) <= 1),
        ("pic right (drone left)", 20, 0, 1.0, lambda r, p, t: r > 2),
        ("pic left (drone right)", -20, 0, 1.0, lambda r, p, t: r < -2),
        ("pic down (climbed)", 0, 20, 1.0, lambda r, p, t: t < -2),
        ("pic up (descended)", 0, -20, 1.0, lambda r, p, t: t > 2),
        ("pic grew (closer)", 0, 0, 1.08, lambda r, p, t: p < -2),
        ("pic shrank (farther)", 0, 0, 0.92, lambda r, p, t: p > 2),
    ]
    ok = True
    for name, x, y, s, check in cases:
        ctrl.reset_motion()
        (roll, pitch, thr), _ = ctrl.step(x, y, s, 0.05)
        (roll, pitch, thr), _ = ctrl.step(x, y, s, 0.05)  # second tick so rates settle
        good = check(roll, pitch, thr)
        ok &= bool(good)
        print(
            f"{name:28s} x{x:+3.0f} y{y:+3.0f} s{s:.2f} -> "
            f"roll {roll:+3d} pitch {pitch:+3d} thr {thr:+3d}  {'PASS' if good else 'FAIL'}"
        )
    # Trim should grow when a constant velocity persists (anti-drift).
    ctrl = WallHoverControl(trim=(0, 0, 0), ki=0.5, kp=0, kv=0, kp_y=0, kv_y=0, ks=0, kvs=0)
    x = 0.0
    for _ in range(20):
        x += 5.0  # ~100 px/s at dt=0.05
        ctrl.step(x, 0.0, 1.0, 0.05)
    trim_ok = ctrl.trim[0] > 1.0
    ok &= trim_ok
    print(f"{'trim learns from drift':28s} trim_r={ctrl.trim[0]:+.2f}  {'PASS' if trim_ok else 'FAIL'}")

    # Growing lateral error should ramp roll_push and exceed the base roll limit.
    ctrl = WallHoverControl(trim=(0, 0, 0), ki=0.0, pitch_bias=0, roll_push_rate=80.0)
    x = 0.0
    roll = 0
    info = {"roll_push": 0.0}
    for _ in range(40):
        x -= 4.0  # |x| growing, vx negative
        (roll, _, _), info = ctrl.step(x, 0.0, 1.0, 0.05)
    push_ok = info["roll_push"] > 5.0 and roll <= -31
    ok &= push_ok
    print(
        f"{'roll push while losing':28s} push={info['roll_push']:.1f} roll={roll:+d}  "
        f"{'PASS' if push_ok else 'FAIL'}"
    )
    print("SELFTEST", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def parse_args(argv):
    def arg(name, default=None, cast=float):
        if name not in argv:
            return default
        return cast(argv[argv.index(name) + 1])

    return arg


def main():
    argv = sys.argv
    if "--selftest" in argv:
        selftest()

    arg = parse_args(argv)
    fly = "--fly" in argv
    dry = "--dry" in argv
    if fly == dry:
        # allow `wall_hover.py --dry` or `--fly N`; also bare seconds after --dry/--fly
        sys.exit(__doc__)

    if fly:
        secs = arg("--fly", 120.0)
    else:
        secs = arg("--dry", 20.0)
        # `python wall_hover.py --dry` with optional duration as next token if numeric
        idx = argv.index("--dry")
        if idx + 1 < len(argv) and not argv[idx + 1].startswith("-"):
            try:
                secs = float(argv[idx + 1])
            except ValueError:
                pass

    pitch_bias = arg("--pitch-trim", 0.0, float)
    settle = arg("--settle", 3.0, float)
    load_trim_flag = "--load-trim" in argv
    matcher = argv[argv.index("--matcher") + 1] if "--matcher" in argv else DEFAULT_MATCHER
    if not os.path.isabs(matcher):
        matcher = os.path.join(HERE, matcher)
    if not os.path.exists(matcher):
        die(f"matcher not found: {matcher}")

    trim = default_flight_trim(load=load_trim_flag)
    ctrl = WallHoverControl(pitch_bias=pitch_bias, trim=trim)

    import msvcrt
    from ufo_fly import Drone, Video

    drone, video = Drone(), Video()
    flown = False
    try:
        if not wait_frame(video):
            die("no video from the drone (is the PC on the drone WiFi?)")
        if fly:
            if not drone.last_reply or time.time() - drone.last_reply > 2:
                die("NOT READY: no reply from the drone -> no takeoff")
            if input(
                f"REAL FLIGHT, wall hover {secs:.0f} s. Area clear, drone on the floor? "
                "Press Enter to FLY (n + Enter cancels): "
            ).strip().lower() in ("n", "no"):
                die("cancelled")
            flown = True
        reason, _ = run_loop(
            drone,
            video,
            secs,
            ctrl,
            matcher,
            msvcrt,
            settle=settle,
            fly=fly,
            persist_trim=load_trim_flag,
        )
        if reason == "stop":
            flown = False
    finally:
        if flown:
            with drone.lock:
                drone.sticks.update(roll=128, pitch=128, yaw=128, thr=128)
            drone.land_and_stop()
        drone.stop.set()
        video.stop.set()


if __name__ == "__main__":
    main()
