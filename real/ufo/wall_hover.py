"""Wall hover (phase 3): lock a front-camera wall reference at takeoff start, hold with clamped PD + trim.

Reference at t=0. Ignore image-y (altitude) through climb/stop-climb until |vy| is nearly zero, then
lock a fresh altitude reference and enable full x/y/s hold. On match failure (takeoff or hold),
the current frame becomes the new reference (hard re-anchor) and control continues.

Takeoff: ARM, pulse thr -5→0→-10→0→-15… until picture-y moves; freeze thr while wall-closing;
coast 0.5s after y-move, then cut thr to STOP_CLIMB_THR (-20).
Default pitch-trim -30 (lean back). If the picture grows (closing), keep raising pitch-back
until scale backs off; while closing hard, hold thr and cap roll (pitch owns the wall).
When armed, after stop-climb thr stays at STOP_CLIMB_THR (-20). Every frame is saved/pushed.
If lateral error is still growing (x and vx same sign), roll push ramps up until the slide reverses, then decays.

Signs (front camera, same as vision_hold / rise10):
  picture right (x > 0)  -> drone drifted left  -> roll right  (+)
  picture down  (y > 0)  -> drone climbed       -> throttle down (-)
  picture grows (s > 1)  -> drone came closer   -> pitch back    (-)

  python wall_hover.py --selftest
  python wall_hover.py --dry 20                 # motors off; live corrections from the camera
  python wall_hover.py --fly 120 --pitch-trim -30
  python ufo_session.py wall_hover.py --fly 120 --pitch-trim -30

Trim (learned lean against constant drift) is loaded/saved in trim.json.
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

HERE = os.path.dirname(os.path.abspath(__file__))
TRIM_PATH = os.path.join(HERE, "trim.json")
DEFAULT_MATCHER = os.path.join(HERE, "wall_flow_v3.py")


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
        pitch_bias=-30.0,  # lean back against forward creep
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

    def step(self, x, y, s, dt):
        """-> (roll, pitch, thr) stick offsets from 128, and a measurement dict."""
        cur = np.array([float(x), float(y), float(s)], dtype=float)
        if self.prev is not None and dt > 0.02:
            raw_v = (cur - self.prev) / dt
            # scale channel of prev/cur is absolute scale, rate is d(s)/dt
            self.vel = 0.6 * self.vel + 0.4 * raw_v
        self.prev = cur

        ex = self._dz(x, self.dead_px)
        ey = self._dz(y, self.dead_px)
        es = self._dz(s - 1.0, self.dead_s)
        vx, vy, vs = self.vel

        if dt > 0:
            # Integrate residual image velocity into trim (same idea as vision_hold front camera).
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


# Armed: pulse thr more negative each try (-5→0→-10→0…) — positive pulses never lifted; try neg.
# Altitude (y) stays ignored until climb is stopped AND |vy| is nearly calm, then re-lock.
CLIMB_PULSE_START = -5  # first try (below stick center)
CLIMB_PULSE_STEP = -5  # -5 → -10 → -15 → …
CLIMB_PULSE_LIMIT = -55  # give up after a failed hold at this level (most negative)
CLIMB_PULSE_HOLD_S = 1.0  # hold each try looking for picture-y
CLIMB_PULSE_ZERO_S = 0.5  # settle at thr=0 between tries
CLIMB_GIVE_UP = 45.0  # wall-clock budget for the whole pulse sequence
Y_CLIMB_PX = 10  # picture-down vs t0/live this far => climb started (change in y)
LIFT_PX = 20  # stronger y move => definitely left the floor
STOP_CLIMB_AFTER_S = 0.5  # after y-change seen, hold ramp this long then cut thr
STOP_CLIMB_THR = -20  # below-center gas; earlier flights hovered better with this cut
VY_LOCK_THRESH_PX_S = 12.0  # |vy_ema| must stay at/below this to enable y
VY_LOCK_STREAK = 4  # consecutive calm samples before altitude re-lock (~0.3–0.5 s)
ALT_LOCK_GIVE_UP_S = 8.0  # after stop-climb, abort if never calm enough to lock y
# Closing on the wall (s grows): escalate pitch-back until scale really moves away
# (same idea as thr until y moves / roll_push until vx flips) — not a soft time cap only.
CLOSE_START = 1.05  # begin push-back once picture is ~5% larger than ref
CLOSE_STEP = 4  # extra pitch-back units per step (negative pitch = lean back)
CLOSE_STEP_S = 0.12
CLOSE_MAX_EXTRA = 85  # allow near-full stick with pitch_bias -30
CLOSE_SETTLE_DS = 0.04  # s must fall this far from peak = real push-back working
CLOSE_VS_RELIEF = -0.08  # or scale rate clearly shrinking
# During takeoff (ignore_y): keep pitch aggressive; do NOT slam roll (100428: roll +70
# with x→+54 while pitch already −90 and thr low — sideways thrash into the wall).
TAKEOFF_ROLL_GAIN = 1.0  # was 2.0 — lateral 2× was overpowering
TAKEOFF_PITCH_GAIN = 2.0  # multiply PD pitch correction beyond pitch_bias (s channel)
TAKEOFF_ROLL_LIMIT = 35  # was 70
CLOSE_ROLL_LIMIT = 12  # while closing hard: almost no roll — pitch owns the wall fight
TAKEOFF_CLOSE_STEP = 8  # faster pitch-back steps while still ignoring y
DEBUG_ROLL_ZERO = True  # debug: force roll stick to 0 always (ignore PD / takeoff / close caps)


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


def run_loop(drone, video, secs, ctrl, matcher_path, msvcrt, settle=3.0, fly=True):
    """Lock wall ref at first frame; ignore y until stop-climb and |vy| calm; re-lock; hold.

    `settle` is kept as CLI compatibility but ignored.
    Fly: ARM, pulse thr levels until picture y moves (freeze while wall-closing); coast
    STOP_CLIMB_AFTER_S then ease to hover_thr; lock y when |vy_ema| calm.
    """
    del settle  # altitude lock is vy-calm based; argument retained for callers
    out = os.path.join(HERE, "flights", time.strftime("%Y%m%d-%H%M%S") + "-wallhover")
    os.makedirs(out)
    log = csv.writer(open(os.path.join(out, "log.csv"), "w", newline=""))
    log.writerow(
        (
            "t phase ok x y s n rekeys "
            "vx vy vs ignore_y armed hover_thr close_extra "
            "roll pitch thr trim_r trim_p trim_t roll_push"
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

    anchor, rise = make_anchor(matcher_path)
    note(
        f"wall_hover: matcher={os.path.basename(matcher_path)} trim={ctrl.trim.tolist()} "
        f"pitch_bias={ctrl.pitch_bias:+.0f} armed={int(armed)} | ref at t=0; "
        f"thr pulses {CLIMB_PULSE_START},{CLIMB_PULSE_START+CLIMB_PULSE_STEP},… "
        f"until y>={Y_CLIMB_PX:.0f}px "
        f"(hold thr while wall-closing), coast {STOP_CLIMB_AFTER_S:.1f}s then "
        f"then thr {STOP_CLIMB_THR:+d}; "
        f"alt lock when |vy|<={VY_LOCK_THRESH_PX_S:.0f} for {VY_LOCK_STREAK} frames; "
        f"close escalate if s>={CLOSE_START:.2f} until scale relief"
        f"{'; DEBUG roll=0' if DEBUG_ROLL_ZERO else ''}"
    )
    t0 = time.time()

    last, last_t, reason = None, time.time(), None
    alt_locked = False  # False until stop-climb and calm |vy| re-lock (full x/y/s)
    alt_lock_t = None
    end = t0 + (CLIMB_GIVE_UP if armed else 0) + ALT_LOCK_GIVE_UP_S + secs
    ctrl.reset_motion()

    ramp = 0
    hover_thr = 0
    hard_rekeys = 0  # match-fail hard re-anchors (separate from Anchor soft rekeys)
    lifted = not armed  # dry / already-up: skip climb wait
    lift_t = t0 if not armed else None
    lift_ref = None  # frozen t0 gray for liftoff cue (survives hard re-anchors)
    close_since = None  # when s first exceeded CLOSE_START (for pitch-back ramp)
    close_extra = 0
    close_peak_s = 1.0
    close_relieved = False
    close_last_step_t = None
    thr_hold_wall_noted = False
    pulse_level = CLIMB_PULSE_START
    pulse_phase = "hold"  # hold at pulse_level, or "zero" between tries
    pulse_phase_t = t0
    prev_gray = None
    vy_ema = 0.0
    vy_streak = 0
    climb_t = None  # when picture-y climb first seen
    stopping = False

    while time.time() < end and reason is None:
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
            time.sleep(0.005)
            continue
        now = time.time()
        dt = now - last_t
        last, last_t = fr, now
        t_rel = now - t0
        vw.write(cv2.resize(fr, (320, 240)))

        frame_i += 1
        save_flow_frame(fr, frames_dir, frame_i, t_rel)

        roll = thr = 0
        pitch = int(ctrl.pitch_bias)
        m = dict(ok=False, x=0.0, y=0.0, s=1.0, n=0)
        info = dict(vx=0.0, vy=0.0, vs=0.0, trim_r=ctrl.trim[0], trim_p=ctrl.trim[1], trim_t=ctrl.trim[2])
        ignore_y = not alt_locked

        # First usable frame: lock reference at t≈0.
        if rise.ref is None:
            n0 = anchor.lock(fr)
            if n0 < getattr(rise, "lock_min", 15):
                rise.ref = None
                note(f"wall_hover: t0 ref weak ({n0} points); keep trying")
            else:
                lift_ref = rise.ref.copy() if hasattr(rise.ref, "copy") else rise.ref
                save_reference_frame(fr, out)
                note(
                    f"wall_hover: t0 reference on {n0} points "
                    f"(ignore y until stop-climb and |vy|<={VY_LOCK_THRESH_PX_S:.0f})"
                )
            # Fall through: may still ramp thr this tick when armed.

        phase = "hold" if alt_locked else ("takeoff" if rise.ref is not None else "wait_ref")

        if rise.ref is not None:
            m = anchor.update(fr)
            if not m["ok"]:
                # Match failed in takeoff or hold: current frame becomes the new home; keep flying.
                n_re = anchor.lock(fr)
                hard_rekeys += 1
                ctrl.reset_motion()
                note(
                    f"wall_hover: match fail during {phase} at t={t_rel:.2f}s -> new ref "
                    f"({n_re} points, hard_rekeys={hard_rekeys})"
                )
                m = dict(ok=True, x=0.0, y=0.0, s=1.0, n=n_re)
            else:
                x_cmd, y_cmd, s_cmd = m["x"], (0.0 if ignore_y else m["y"]), m["s"]
                (roll, pitch, thr), info = ctrl.step(x_cmd, y_cmd, s_cmd, dt)
                if ignore_y:
                    # Pitch harder for wall distance; roll capped gently (not 2×/±70).
                    bias = int(ctrl.pitch_bias)
                    pitch_corr = pitch - bias
                    roll = int(
                        max(
                            -TAKEOFF_ROLL_LIMIT,
                            min(TAKEOFF_ROLL_LIMIT, int(roll * TAKEOFF_ROLL_GAIN)),
                        )
                    )
                    pitch = int(max(-90, min(90, bias + pitch_corr * TAKEOFF_PITCH_GAIN)))
                if alt_locked:
                    reason = fence(
                        dict(ok=True, x=m["x"], y=m["y"], s=m["s"], n=m["n"]),
                        anchor.min_ok,
                    )

        # Frame-to-frame vertical rate — calm lock after stop-climb (not the climb trigger).
        p_ff = frame_to_frame_shift(rise, prev_gray, fr) if dt > 0.02 else None
        if p_ff is not None and p_ff[3] >= getattr(rise, "min_ok", 8) and dt > 0.02:
            vy_ff = p_ff[1] / dt
            vy_ema = 0.6 * vy_ema + 0.4 * vy_ff if climb_t is not None else vy_ff
            if lifted and abs(vy_ema) <= VY_LOCK_THRESH_PX_S:
                vy_streak += 1
            else:
                vy_streak = 0
        else:
            if p_ff is not None and p_ff[3] >= 4 and dt > 0.02:
                rough = p_ff[1] / dt
                if abs(rough) > 2 * VY_LOCK_THRESH_PX_S:
                    vy_streak = 0
                    vy_ema = 0.6 * vy_ema + 0.4 * rough
        prev_gray = rise._gray(fr)

        # Climb / liftoff: picture-down y from frozen t0 OR live match (rekeys used to hide y).
        y_t0 = None
        y_live = float(m["y"]) if m.get("ok") else None
        if armed and not lifted and lift_ref is not None and dt > 0.02:
            old_ref = rise.ref
            rise.ref = lift_ref
            try:
                p_lift, _ = rise.measure(fr)
            finally:
                rise.ref = old_ref
            if p_lift is not None and p_lift[3] >= getattr(rise, "min_ok", 8):
                y_t0 = float(p_lift[1])
        y_cue = None
        if y_t0 is not None:
            y_cue = y_t0
        if y_live is not None:
            y_cue = y_live if y_cue is None else max(y_cue, y_live)
        if armed and not lifted and y_cue is not None:
            if climb_t is None and y_cue >= Y_CLIMB_PX:
                climb_t = now
                src = "t0" if (y_t0 is not None and y_t0 >= Y_CLIMB_PX) else "live"
                note(
                    f"wall_hover: climb seen at t={t_rel:.2f}s "
                    f"(y={y_cue:+.1f} px via {src}, ramp={ramp:+d}) -> stop thr ramp, "
                    f"coast {STOP_CLIMB_AFTER_S:.1f}s then ease altitude"
                )
            if (
                y_cue >= LIFT_PX
                and climb_t is not None
                and now >= climb_t + STOP_CLIMB_AFTER_S
            ):
                lifted = True
                lift_t = now
                stopping = True
                hover_thr = STOP_CLIMB_THR
                note(
                    f"wall_hover: liftoff at t={t_rel:.2f}s (y={y_cue:+.1f} px, "
                    f"ramp={ramp:+d}, hover_thr={hover_thr:+d})"
                )

        # Enable y only after climb is stopped and vertical rate is nearly zero (not on a timer).
        if (
            rise.ref is not None
            and not alt_locked
            and lifted
            and stopping
            and vy_streak >= VY_LOCK_STREAK
            and abs(vy_ema) <= VY_LOCK_THRESH_PX_S
        ):
            n1 = anchor.lock(fr)
            ctrl.reset_motion()
            if n1 < getattr(rise, "lock_min", 15):
                note(f"wall_hover: calm but altitude re-lock weak ({n1} points); keep waiting")
                vy_streak = 0
            else:
                alt_locked = True
                alt_lock_t = now
                end = alt_lock_t + secs
                if armed and hover_thr == 0:
                    hover_thr = STOP_CLIMB_THR
                save_reference_frame(fr, out)
                note(
                    f"wall_hover: altitude reference at t={t_rel:.2f}s on {n1} points "
                    f"(y enabled, vy_ema={vy_ema:+.1f} px/s, streak={vy_streak}"
                    f"{f', hover_thr={hover_thr:+d}' if armed else ''})"
                )
                phase = "hold"
                ignore_y = False
        elif (
            lifted
            and not alt_locked
            and lift_t is not None
            and now - lift_t >= ALT_LOCK_GIVE_UP_S
        ):
            reason = (
                f"no calm altitude lock in {ALT_LOCK_GIVE_UP_S:.0f}s after liftoff "
                f"(stopping={int(stopping)} vy_ema={vy_ema:+.1f} px/s streak={vy_streak})"
            )

        # Closing on the wall: escalate pitch-back until scale backs off (before thr so we
        # can freeze the climb ramp while still closing hard).
        s_now = float(m.get("s", 1.0))
        vs_now = float(info.get("vs", 0.0))
        if m.get("ok") and s_now >= CLOSE_START:
            if close_since is None:
                close_since = now
                close_peak_s = s_now
                close_extra = 0
                close_relieved = False
                close_last_step_t = now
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
                elif close_last_step_t is not None and now - close_last_step_t >= CLOSE_STEP_S:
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
            # Pitch-back owns wall distance; big roll was sliding us along/into the wall.
            prev_roll = roll
            roll = int(max(-CLOSE_ROLL_LIMIT, min(CLOSE_ROLL_LIMIT, roll)))
            if abs(prev_roll) > CLOSE_ROLL_LIMIT and abs(prev_roll - roll) >= 5:
                note(
                    f"wall_hover: roll cap {prev_roll:+d}->{roll:+d} while closing "
                    f"s={s_now:.3f} at t={t_rel:.2f}s"
                )

        if armed and not lifted:
            # Pulse thr until y moves; freeze while wall-closing; coast 0.5s; ease altitude.
            if climb_t is None:
                if closing_hard:
                    if ramp <= 0:
                        ramp = pulse_level
                    thr = ramp  # do not raise gas into the wall
                    phase = "takeoff_wall"
                    end = max(end, now + 2.0)
                    if not thr_hold_wall_noted:
                        note(
                            f"wall_hover: thr hold at {ramp:+d} for wall close "
                            f"s={s_now:.3f} at t={t_rel:.2f}s"
                        )
                        thr_hold_wall_noted = True
                elif pulse_phase == "hold":
                    ramp = pulse_level
                    thr = pulse_level
                    phase = "takeoff"
                    if now - pulse_phase_t >= CLIMB_PULSE_HOLD_S:
                        note(
                            f"wall_hover: pulse thr={pulse_level:+d} no y in "
                            f"{CLIMB_PULSE_HOLD_S:.1f}s at t={t_rel:.2f}s -> thr 0"
                        )
                        if pulse_level <= CLIMB_PULSE_LIMIT:
                            reason = (
                                f"no y-change liftoff after pulse thr={pulse_level:+d}"
                            )
                        else:
                            pulse_phase = "zero"
                            pulse_phase_t = now
                            thr = 0
                else:  # zero between pulses
                    thr = 0
                    phase = "takeoff_zero"
                    if now - pulse_phase_t >= CLIMB_PULSE_ZERO_S:
                        pulse_level = max(
                            CLIMB_PULSE_LIMIT, pulse_level + CLIMB_PULSE_STEP
                        )
                        pulse_phase = "hold"
                        pulse_phase_t = now
                        ramp = pulse_level
                        thr = pulse_level
                        note(
                            f"wall_hover: pulse try thr={pulse_level:+d} "
                            f"at t={t_rel:.2f}s"
                        )
                if t_rel >= CLIMB_GIVE_UP and reason is None and climb_t is None:
                    reason = (
                        f"no y-change liftoff in {CLIMB_GIVE_UP:.0f}s "
                        f"(last pulse thr={pulse_level:+d})"
                    )
            elif now < climb_t + STOP_CLIMB_AFTER_S:
                thr = ramp  # y moved: stop increasing, hold briefly
                phase = "coast_climb"
            else:
                hover_thr = STOP_CLIMB_THR
                if not stopping:
                    note(
                        f"wall_hover: stop-climb at t={t_rel:.2f}s "
                        f"({STOP_CLIMB_AFTER_S:.1f}s after y-change; thr {STOP_CLIMB_THR:+d})"
                    )
                stopping = True
                thr = hover_thr
                lifted = True
                lift_t = now
                phase = "stop_climb"
        elif armed and lifted and not alt_locked:
            # Hold below-center thr while waiting for calm vy (worked better than mild cut).
            thr = hover_thr if hover_thr else STOP_CLIMB_THR
            if stopping:
                phase = "stop_climb"
        elif armed and alt_locked:
            thr = int(max(-127, min(127, hover_thr + thr)))

        if DEBUG_ROLL_ZERO:
            roll = 0

        log.writerow(
            [
                f"{t_rel:.2f}",
                phase,
                int(m["ok"]),
                f"{m['x']:.1f}",
                f"{m['y']:.1f}",
                f"{m['s']:.3f}",
                m["n"],
                anchor.rekeys + hard_rekeys,
                f"{info.get('vx', 0):.1f}",
                f"{info.get('vy', 0):.1f}",
                f"{info.get('vs', 0):.3f}",
                int(ignore_y),
                int(armed),
                hover_thr if armed else "",
                close_extra,
                roll,
                pitch,
                thr,
                f"{info.get('trim_r', ctrl.trim[0]):.2f}",
                f"{info.get('trim_p', ctrl.trim[1]):.2f}",
                f"{info.get('trim_t', ctrl.trim[2]):.2f}",
                f"{info.get('roll_push', 0):.1f}",
            ]
        )
        if fly:
            with drone.lock:
                drone.sticks.update(roll=128 + roll, pitch=128 + pitch, thr=128 + thr, yaw=128)
        elif int(t_rel * 5) != int((t_rel - dt) * 5):
            print(
                f"{phase:12} t={t_rel:5.2f} ignore_y={int(ignore_y)} "
                f"ok={m['ok']} x{m['x']:+6.1f} y{m['y']:+6.1f} "
                f"-> roll {roll:+3d} pitch {pitch:+3d} thr {thr:+3d} "
                f"push={info.get('roll_push', 0):.0f}"
            )

    vw.release()
    held = max(0.0, time.time() - alt_lock_t) if alt_lock_t else 0.0
    end_reason = reason or "time is up"
    note(
        f"wall_hover end: {end_reason} | held {held:.1f}s/{secs:.0f}s | "
        f"soft_rekeys {anchor.rekeys} hard_rekeys {hard_rekeys} | black box: {out}"
    )
    save_trim(ctrl.trim, source=out)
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

    pitch_bias = arg("--pitch-trim", -30.0, float)
    settle = arg("--settle", 3.0, float)
    matcher = argv[argv.index("--matcher") + 1] if "--matcher" in argv else DEFAULT_MATCHER
    if not os.path.isabs(matcher):
        matcher = os.path.join(HERE, matcher)
    if not os.path.exists(matcher):
        die(f"matcher not found: {matcher}")

    trim = load_trim()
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
            drone, video, secs, ctrl, matcher, msvcrt, settle=settle, fly=fly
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
