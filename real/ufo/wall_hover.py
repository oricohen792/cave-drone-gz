"""Wall hover (phase 3): lock a front-camera wall reference when climb has stopped, then hold with
clamped PD + slow trim so gradual stick offsets still beat natural drift.

Detect first climb (vy > ~40 px/s). 0.5 s later command throttle-down to stop gaining altitude, then lock
when |vy_ema| stays <= 12 px/s for 4 samples. Every frame is saved and pushed.

Takeoff: if drone.armed (console ARM), ramp throttle until climb is seen; else press the TAKEOFF flag.
When armed, hold throttle is centered on liftoff_thr - HOVER_BELOW (128 is not hover after ARM).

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
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRIM_PATH = os.path.join(HERE, "trim.json")
DEFAULT_MATCHER = os.path.join(HERE, "wall_flow_v3.py")


class WallHoverControl:
    """u = clamp(Kp*error + Kv*rate + trim). Trim integrates residual velocity (anti-drift)."""

    def __init__(
        self,
        kp=0.25,
        kv=0.12,
        kp_y=0.5,
        kv_y=0.2,
        ks=160.0,
        kvs=8.0,
        ki=0.08,
        dead_px=3.0,
        dead_s=0.02,
        limit=30,
        thr_limit=40,
        trim_limit=30,
        pitch_bias=0.0,
        trim=(0.0, 0.0, 0.0),
    ):
        self.kp, self.kv = kp, kv
        self.kp_y, self.kv_y = kp_y, kv_y
        self.ks, self.kvs = ks, kvs
        self.ki = ki
        self.dead_px, self.dead_s = dead_px, dead_s
        self.limit, self.thr_limit = limit, thr_limit
        self.trim_limit = trim_limit
        self.pitch_bias = float(pitch_bias)
        self.trim = np.array(trim, dtype=float)  # roll, pitch, thr offsets
        if self.trim.shape != (3,):
            t = np.zeros(3)
            t[: min(3, len(self.trim))] = self.trim.ravel()[:3]
            self.trim = t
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

    def step(self, x, y, s, dt):
        """-> (roll, pitch, thr) stick offsets from 128, and a measurement dict."""
        cur = np.array([float(x), float(y), float(s)], dtype=float)
        if self.prev is not None and dt > 0.02:
            raw = (cur - self.prev) / dt
            # scale channel of prev/cur is absolute scale, rate is d(s)/dt
            self.vel = 0.6 * self.vel + 0.4 * raw
        self.prev = cur

        ex = self._dz(x, self.dead_px)
        ey = self._dz(y, self.dead_px)
        es = self._dz(s - 1.0, self.dead_s)
        vx, vy, vs = self.vel

        if dt > 0:
            # Integrate residual image velocity into trim (same idea as vision_hold front camera).
            self.trim += self.ki * np.array([vx, -20.0 * vs, -vy]) * dt
            self.trim = np.clip(self.trim, -self.trim_limit, self.trim_limit)

        def clamp(v, lim):
            return int(max(-lim, min(lim, v)))

        roll = clamp(self.kp * ex + self.kv * vx + self.trim[0], self.limit)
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


# Lock when climb (image-y rate) has nearly stopped — after actively cutting the climb.
# Picture-down (y > 0) means the drone climbed. ~12 px/s is well below climb rates in flight logs.
VY_LOCK_THRESH_PX_S = 12.0
VY_CLIMB_PX_S = 40.0  # first climb = vy above this (not |vy|; ignores pad noise / brief dips)
VY_LOCK_STREAK = 4  # consecutive calm samples (~0.3–0.5 s)
STOP_CLIMB_AFTER_S = 0.5  # after first climb, wait this long then cut throttle
STOP_CLIMB_THR = -20  # unarmed: stick offset to stop gaining altitude
LOCK_GIVE_UP_S = 20.0  # abort if never calm enough to lock
# Armed (console): no TAKEOFF flag — ramp thr until wall climb, then hold around hover_thr.
CLIMB_START, CLIMB_STEP, CLIMB_GIVE_UP = 60, 10, 6.0
HOVER_BELOW = 10  # hover_thr = liftoff_ramp - HOVER_BELOW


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


def run_loop(drone, video, secs, ctrl, matcher_path, msvcrt, settle=3.0, fly=True):
    """Takeoff (TAKEOFF flag or armed thr ramp), cut climb 0.5s after first upward vy, lock, PD hold.

    `settle` is kept as CLI compatibility but ignored for lock timing (vy-based lock).
    If drone.armed (console), TAKEOFF is not used; throttle ramps until wall climb is seen.
    """
    from ufo_fly import TAKEOFF, TAKEOFF_S

    del settle  # lock is vy-based; argument retained so callers need not change
    armed = bool(getattr(drone, "armed", False))
    anchor, rise = make_anchor(matcher_path)
    note(
        f"wall_hover: matcher={os.path.basename(matcher_path)} trim={ctrl.trim.tolist()} "
        f"pitch_bias={ctrl.pitch_bias:+.0f} armed={int(armed)} | "
        f"{'thr ramp until climb' if armed else 'TAKEOFF flag'}; after climb wait "
        f"{STOP_CLIMB_AFTER_S:.1f}s then cut; lock when |vy|<={VY_LOCK_THRESH_PX_S:.0f} "
        f"for {VY_LOCK_STREAK} frames"
    )
    out = os.path.join(HERE, "flights", time.strftime("%Y%m%d-%H%M%S") + "-wallhover")
    os.makedirs(out)
    log = csv.writer(open(os.path.join(out, "log.csv"), "w", newline=""))
    log.writerow(
        (
            "t phase ok x y s n rekeys "
            "vx vy vs vy_ff vy_ema vy_streak seen_climb armed hover_thr "
            "roll pitch thr trim_r trim_p trim_t"
        ).split()
    )
    vw = cv2.VideoWriter(
        os.path.join(out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240)
    )
    frames_dir = os.path.join(out, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    frame_i = 0

    if fly and not armed:
        drone.press(TAKEOFF, TAKEOFF_S)
    t0 = time.time()

    locked, last, last_t, lost_since, reason = False, None, time.time(), None, None
    lock_t = None
    end = t0 + LOCK_GIVE_UP_S + secs  # until lock, then rewritten to lock_t + secs
    ctrl.reset_motion()

    prev_gray = None
    vy_ff = 0.0
    vy_ema = 0.0
    vy_streak = 0
    ff_n = 0
    climb_t = None  # wall-clock when first positive climb was seen
    stopping = False
    ramp = 0
    hover_thr = 0  # armed: liftoff_ramp - HOVER_BELOW; unused when not armed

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

        # Keep every camera frame we process (before and after lock).
        frame_i += 1
        save_flow_frame(fr, frames_dir, frame_i, t_rel)

        roll = thr = 0
        pitch = int(ctrl.pitch_bias)
        m = dict(ok=False, x=0.0, y=0.0, s=1.0, n=0)
        info = dict(vx=0.0, vy=0.0, vs=0.0, trim_r=ctrl.trim[0], trim_p=ctrl.trim[1], trim_t=ctrl.trim[2])
        phase = "hold" if locked else "wait_climb"

        # Frame-to-frame vertical rate (picture down = climbed) for lock decision + logging.
        p_ff = frame_to_frame_shift(rise, prev_gray, fr) if dt > 0.02 else None
        if p_ff is not None and p_ff[3] >= getattr(rise, "min_ok", 8):
            vy_ff = p_ff[1] / dt
            ff_n = p_ff[3]
            vy_ema = 0.6 * vy_ema + 0.4 * vy_ff if climb_t is not None or vy_streak else vy_ff
            if climb_t is None and vy_ema >= VY_CLIMB_PX_S:
                climb_t = now
                if armed:
                    hover_thr = max(-127, ramp - HOVER_BELOW)
                note(
                    f"wall_hover: climb seen at t={t_rel:.2f}s (vy_ema={vy_ema:+.1f} px/s"
                    f"{f', hover_thr={hover_thr:+d}' if armed else ''})"
                )
            if stopping and abs(vy_ema) <= VY_LOCK_THRESH_PX_S:
                vy_streak += 1
            else:
                vy_streak = 0
        else:
            vy_ff = float("nan")
            ff_n = 0 if p_ff is None else p_ff[3]
            # Do not break streak on a single failed match; update climb / reset on clear fast climb.
            if p_ff is not None and p_ff[3] >= 4 and dt > 0.02:
                rough = p_ff[1] / dt
                if climb_t is None and rough >= VY_CLIMB_PX_S:
                    climb_t = now
                    if armed:
                        hover_thr = max(-127, ramp - HOVER_BELOW)
                    note(
                        f"wall_hover: climb seen at t={t_rel:.2f}s (vy_rough={rough:+.1f} px/s"
                        f"{f', hover_thr={hover_thr:+d}' if armed else ''})"
                    )
                if abs(rough) > 2 * VY_LOCK_THRESH_PX_S:
                    vy_streak = 0
                    vy_ema = 0.6 * vy_ema + 0.4 * rough

        prev_gray = rise._gray(fr)

        if not locked:
            if climb_t is None:
                if armed:
                    # Direct throttle: ramp until wall climb is seen (console blocks TAKEOFF).
                    phase = "climb_ramp"
                    ramp = min(127, CLIMB_START + int(t_rel / 0.5) * CLIMB_STEP)
                    thr = ramp
                    if t_rel >= CLIMB_GIVE_UP:
                        reason = f"no climb in {CLIMB_GIVE_UP:.0f}s (throttle reached {ramp:+d})"
                else:
                    phase = "wait_climb"
            elif now < climb_t + STOP_CLIMB_AFTER_S:
                phase = "coast_climb"
                if armed:
                    thr = ramp  # keep liftoff thr briefly before cutting
            else:
                stop_thr = hover_thr if armed else STOP_CLIMB_THR
                if not stopping:
                    note(
                        f"wall_hover: stop-climb at t={t_rel:.2f}s "
                        f"({STOP_CLIMB_AFTER_S:.1f}s after climb; thr {stop_thr:+d})"
                    )
                stopping = True
                phase = "stop_climb"
                thr = stop_thr
            calm = (
                stopping
                and vy_streak >= VY_LOCK_STREAK
                and abs(vy_ema) <= VY_LOCK_THRESH_PX_S
            )
            if calm:
                n = anchor.lock(fr)
                if n < getattr(rise, "lock_min", 15):
                    note(f"wall_hover: calm but not enough detail ({n} points); keep waiting")
                    vy_streak = 0
                else:
                    locked = True
                    lock_t = now
                    end = lock_t + secs
                    ctrl.reset_motion()
                    save_reference_frame(fr, out)
                    phase = "hold"
                    note(
                        f"wall_hover: LOCKED at t={t_rel:.2f}s on {n} points "
                        f"(vy_ema={vy_ema:+.1f} px/s, streak={vy_streak}"
                        f"{f', hover_thr={hover_thr:+d}' if armed else ''})"
                    )
            elif climb_t is not None and t_rel >= LOCK_GIVE_UP_S:
                reason = (
                    f"no calm lock in {LOCK_GIVE_UP_S:.0f}s "
                    f"(seen_climb={int(climb_t is not None)} stopping={int(stopping)} "
                    f"vy_ema={vy_ema:+.1f} px/s streak={vy_streak})"
                )
        else:
            m = anchor.update(fr)
            if not m["ok"]:
                lost_since = lost_since or now
                if now - lost_since > 1.0:
                    reason = "picture lost for 1 s"
            else:
                lost_since = None
                (roll, pitch, thr), info = ctrl.step(m["x"], m["y"], m["s"], dt)
                if armed:
                    # After ARM, 128 is not hover — center on the thr that lifted us.
                    thr = int(max(-127, min(127, hover_thr + thr)))
                reason = fence(m, anchor.min_ok)

        log.writerow(
            [
                f"{t_rel:.2f}",
                phase,
                int(m["ok"]),
                f"{m['x']:.1f}",
                f"{m['y']:.1f}",
                f"{m['s']:.3f}",
                m["n"],
                anchor.rekeys,
                f"{info.get('vx', 0):.1f}",
                f"{info.get('vy', 0):.1f}",
                f"{info.get('vs', 0):.3f}",
                f"{vy_ff:.1f}" if vy_ff == vy_ff else "",
                f"{vy_ema:.1f}",
                vy_streak,
                int(climb_t is not None),
                int(armed),
                hover_thr if armed else "",
                roll,
                pitch,
                thr,
                f"{info.get('trim_r', ctrl.trim[0]):.2f}",
                f"{info.get('trim_p', ctrl.trim[1]):.2f}",
                f"{info.get('trim_t', ctrl.trim[2]):.2f}",
            ]
        )
        if fly:
            with drone.lock:
                drone.sticks.update(roll=128 + roll, pitch=128 + pitch, thr=128 + thr, yaw=128)
        elif int(t_rel * 5) != int((t_rel - dt) * 5):
            print(
                f"{phase:12} t={t_rel:5.2f} vy_ema={vy_ema:+6.1f} streak={vy_streak} "
                f"climb={int(climb_t is not None)} stop={int(stopping)} armed={int(armed)} "
                f"ok={m['ok']} x{m['x']:+6.1f} y{m['y']:+6.1f} "
                f"-> roll {roll:+3d} pitch {pitch:+3d} thr {thr:+3d}"
            )

    vw.release()
    held = max(0.0, time.time() - lock_t) if lock_t else 0.0
    end_reason = reason or "time is up"
    note(
        f"wall_hover end: {end_reason} | held {held:.1f}s/{secs:.0f}s | "
        f"anchors {anchor.rekeys} | black box: {out}"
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
