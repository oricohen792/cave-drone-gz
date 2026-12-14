"""Run option "manual": Ori's values from the page, then (if "hover" > 0) lock on the carpet, hover over it, land by itself.

1. ARM by the throttle gesture that works (throttle 0 for 1 s, 255 for 0.35 s, 128 for 1 s).
2. "fixed" for `secs` seconds: throttle 128+thr, roll 128+roll, pitch 128+pitch, yaw 128+yaw (the page's values).
3. "lock": same roll / pitch / yaw, throttle 128+hthr (stops climbing), until the picture is sharp (in the air), then that frame is the reference and its center the lock
   point (carpetlock). No sharp frame within LOCK_WAIT_S -> straight to the landing.
4. "hover" for `hover` seconds: the camera looks down; the code keeps the lock point in the middle of the picture.
   Point right of center (x > 0) -> roll right; point below center (y > 0, the drone went past it) -> pitch back:
       roll  = roll  + kx * (x + D * vx)        pitch = pitch - ky * (y + D * vy)      (vx / vy = pixels per second)
   each correction at most +-MAX_CORR, a stick moves at most MAX_STEP per frame; throttle 128+hthr; yaw as on the page. A frame without the point keeps the last
   correction; point lost for RELOCK_S -> a new lock on the next sharp frame, from zero speed (the goal is a steady hover, not that exact
   spot); no valid point at all for LOST_S -> landing.
   kx / ky come from the page: a negative value flips that direction if the drone corrects the wrong way.
5. Landing (no land flag): the same roll / pitch / yaw, throttle to `dthr` over 0.5 s, held `down` seconds, motors off.
With hover = 0 it is the old fixed-values flight (the lock is still watched and drawn, it moves no stick).
Video: green crosshair on the lock point. Black box: what was sent + x / y / s / rot / n / sharpness, and per decision the
frame and reference it used (frame_id, reference_id) so the decisions view can show both pictures.
SPACE = motors off at any moment. Its own file = its own commit.
"""
import csv, os, time

import cv2

from rise10 import note
import carpetlock

HERE = os.path.dirname(os.path.abspath(__file__))
DOWN_S = 3.0           # default: how long it holds the slow-descent throttle before the motors are cut
DESC_THR = -30         # default slow-descent throttle (offset from center); lower = sinks faster
RAMP_S = 0.5           # from the throttle in use to the descent throttle
LOCK_WAIT_S = 2.0      # how long to wait for a sharp picture after the fixed seconds
RELOCK_S = 0.2         # point not found this long while hovering -> lock on a new point (as soon as the picture is sharp)
LOST_S = 1.0           # no valid point at all this long while hovering -> land
MAX_CORR = 40          # biggest roll / pitch correction from the picture
MIN_CTRL_N = 25        # a measurement with fewer features than this moves no stick (19:09: 12 features after a re-lock -> roll -33)
MAX_STEP = 8           # a stick moves at most this much per frame (one wrong measurement can't throw it to the maximum)
D_S = 1.0              # damping: seconds of the point's speed added to its position (0.3 / 0.6 overshot: video ~0.5 s late)
DEFAULTS = dict(secs=1.0, hover=0.0, hthr=0, kx=0.15, ky=0.15, down=DOWN_S, dthr=DESC_THR)
# No limits of our own (Ori): only the channel's own range (byte 0..255 = offset -128..127) and a positive time
LIMITS = dict(thr=(-128, 127), roll=(-128, 127), pitch=(-128, 127), yaw=(-128, 127), secs=(0.05, 1e9), hover=(0.0, 1e9),
              hthr=(-128, 127), kx=(-5.0, 5.0), ky=(-5.0, 5.0), down=(0.0, 1e9), dthr=(-128, 127))


def clean(params):
    """The page's values, inside each channel's range."""
    out = {}
    for k, (lo, hi) in LIMITS.items():
        try:
            v = float(params.get(k, DEFAULTS.get(k, 0)))
        except (TypeError, ValueError):
            v = float(DEFAULTS.get(k, 0.0))
        v = max(lo, min(hi, v))
        out[k] = round(v, 2) if k in ("secs", "down", "hover", "kx", "ky") else int(round(v))
    return out


def label(p):
    s = f"thr {p['thr']:+d}  roll {p['roll']:+d}  pitch {p['pitch']:+d}  yaw {p['yaw']:+d}  {p['secs']:g} s"
    if p.get("hover", 0) > 0:
        s += f"  then lock + hover {p['hover']:g} s (thr {p['hthr']:+d}, kx {p['kx']:g}, ky {p['ky']:g})"
    return s + f"  descent thr {p.get('dthr', DESC_THR):+d} for {p.get('down', DOWN_S):g} s"


def clamp(v, a):
    return max(-a, min(a, v))


def fly(drone, video, msvcrt, params):
    p = clean(params)
    out = os.path.join(HERE, "flights", time.strftime("%Y%m%d-%H%M%S") + "-manual")
    os.makedirs(os.path.join(out, "frames"))
    log = csv.writer(open(os.path.join(out, "log.csv"), "w", newline=""))
    log.writerow("t phase ok x y s n rekeys roll pitch thr yaw sharp rot frame_id reference_id measurement_age_ms "
                 "processing_duration_ms tracking_state measurement_valid vx vy".split())
    vw = cv2.VideoWriter(os.path.join(out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
    base = dict(roll=128 + p["roll"], pitch=128 + p["pitch"], yaw=128 + p["yaw"])
    note(f"manual: ARM, then {label(p)}; landing = throttle to {p['dthr']:+d} over {RAMP_S}s, held {p['down']:g}s, motors off")

    t0 = time.time()
    st = dict(phase="", ph_t=t0, thr=0, roll=128, pitch=128, yaw=128)
    lock, watch = None, carpetlock.CarpetLock()      # lock = the one that steers (from the lock phase); watch = before it
    ref_id, last, frame_i, reason, end = "", None, 0, None, None
    prev_ok, vx, vy, lost_since, relocks = None, 0.0, 0.0, None, 0
    land = {}

    def go(phase, **sticks):
        st.update(phase=phase, ph_t=time.time(), **sticks)
        with drone.lock:
            drone.active = True
            drone.sticks.update(roll=st["roll"], pitch=st["pitch"], yaw=st["yaw"], thr=st["thr"])
        note(f"manual: {phase} roll {st['roll'] - 128:+d} pitch {st['pitch'] - 128:+d} thr {st['thr'] - 128:+d} "
             f"yaw {st['yaw'] - 128:+d} at t={time.time() - t0:.2f}s")

    def start_landing(why):
        note(f"manual: landing ({why}) at t={time.time() - t0:.2f}s")
        land.update(start=st["thr"], t=time.time())
        go("landing", **base)

    go("arm_low", thr=0)
    while True:
        now = time.time()
        el = now - st["ph_t"]
        ph = st["phase"]
        # ---- the plan (time based) ----
        if ph == "arm_low" and el >= 1.0:
            go("arm_high", thr=255)
        elif ph == "arm_high" and el >= 0.35:
            go("arm_center", thr=128)
        elif ph == "arm_center" and el >= 1.0:
            go("fixed", thr=128 + p["thr"], **base)
        elif ph == "fixed" and el >= p["secs"]:
            if p["hover"] > 0:
                lock = carpetlock.CarpetLock()
                go("lock", thr=128 + p["hthr"])      # waiting for the lock on the hover throttle: no more climbing
            else:
                start_landing("fixed seconds done")
        elif ph == "lock" and el >= LOCK_WAIT_S:
            start_landing(f"no sharp picture to lock on within {LOCK_WAIT_S:g}s")
        elif ph == "hover" and el >= p["hover"]:
            start_landing("hover time done")
        elif ph == "landing":
            k = min(1.0, (now - land["t"]) / RAMP_S)
            thr = int(round(land["start"] + (max(0, min(255, 128 + p["dthr"])) - land["start"]) * k))
            if thr != st["thr"]:
                st["thr"] = thr
                with drone.lock:
                    drone.sticks.update(thr=thr)
            if now - land["t"] >= RAMP_S + p["down"]:
                end = reason or "done"
                break
        # ---- keys ----
        if msvcrt is not None and msvcrt.kbhit():
            if msvcrt.getch() == b" ":
                drone.emergency(); note("SPACE: motors off"); time.sleep(1.6); vw.release()
                return "stop", out
            if st["phase"] != "landing":
                reason = "key: land"
                start_landing("key")
        # ---- the picture ----
        fr = video.frame
        if fr is not None and fr is not last:
            last = fr
            tp0 = time.time()
            small = cv2.resize(fr, (320, 240))
            frame_i += 1
            t = tp0 - t0
            cv2.imwrite(os.path.join(out, "frames", f"{frame_i:05d}_t{t:07.2f}.jpg"), small)
            ph = st["phase"]
            if ph.startswith("arm"):
                r = dict(locked=False, ok=False, sharp=carpetlock.sharpness(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)),
                         x=None, y=None, s=None, rot=None, n=0)
            elif lock is not None:
                r = lock.update(small, t)
            else:
                r = watch.update(small, t)
            if r.get("just_locked"):
                ref_id = frame_i
                ref = small.copy()
                cv2.drawMarker(ref, (160, 120), (0, 255, 0), cv2.MARKER_CROSS, 36, 2)
                cv2.circle(ref, (160, 120), 18, (0, 255, 0), 2)
                cv2.imwrite(os.path.join(out, "reference.jpg"), ref)
                if relocks == 0 or lock is None:
                    note(f"manual: locked on the carpet at t={t:.2f}s (sharpness {r['sharp']:.0f}, {r['n']} features)"
                         + ("" if lock is not None else " - watching only"))
                else:
                    note(f"manual: re-locked on a new point at t={t:.2f}s (#{relocks}, sharpness {r['sharp']:.0f})")
                    cv2.imwrite(os.path.join(out, f"reference_{relocks}.jpg"), ref)
                prev_ok, lost_since = None, None
                vx, vy = 0.0, 0.0               # every (re)lock starts from zero speed: the old speed is stale after the blur (19:01: it pushed the wrong way)
                if lock is not None and ph == "lock":
                    go("hover", thr=128 + p["hthr"], **base)
            # speed of the point (pixels per second), smoothed
            if r["ok"] and prev_ok is not None:
                dt = max(0.02, t - prev_ok[0])
                vx = 0.6 * vx + 0.4 * (r["x"] - prev_ok[1]) / dt
                vy = 0.6 * vy + 0.4 * (r["y"] - prev_ok[2]) / dt
            if r["ok"]:
                prev_ok, lost_since = (t, r["x"], r["y"]), None
            elif r["locked"] and lost_since is None:
                lost_since = t
            # ---- the hover decision ----
            if st["phase"] == "hover":
                if r["ok"] and r["n"] >= MIN_CTRL_N:
                    cr = clamp(p["kx"] * (r["x"] + D_S * vx), MAX_CORR)
                    cp = clamp(p["ky"] * (r["y"] + D_S * vy), MAX_CORR)
                    want_r, want_p = base["roll"] + cr, base["pitch"] - cp
                    st["roll"] = max(1, min(255, int(round(st["roll"] + clamp(want_r - st["roll"], MAX_STEP)))))
                    st["pitch"] = max(1, min(255, int(round(st["pitch"] + clamp(want_p - st["pitch"], MAX_STEP)))))
                # no picture this frame: keep the last correction (going back to the page's values pushed it away at 18:50)
                with drone.lock:
                    drone.sticks.update(roll=st["roll"], pitch=st["pitch"])
                if lost_since is not None and t - lost_since >= LOST_S:
                    start_landing(f"no point for {LOST_S:g}s ({relocks} re-locks)")
                elif lost_since is not None and t - lost_since >= RELOCK_S and lock.ref is not None:
                    relocks += 1
                    lock = carpetlock.CarpetLock()      # waits for the next sharp frame, then that is the new point
            proc = (time.time() - tp0) * 1000
            vw.write(carpetlock.draw(small.copy(), r))
            f1 = lambda v, d=1: "" if v is None else f"{v:.{d}f}"
            state = "" if not r["locked"] else ("TRACKING" if r["ok"] else "LOST")
            log.writerow([f"{t:.2f}", st["phase"], int(r["ok"]) if r["locked"] else "", f1(r["x"]), f1(r["y"]), f1(r["s"], 3),
                          r["n"] or "", "", st["roll"] - 128, st["pitch"] - 128, st["thr"] - 128, st["yaw"] - 128,
                          f"{r['sharp']:.0f}", f1(r["rot"]), frame_i, ref_id, f"{proc:.1f}", f"{proc:.1f}", state,
                          int(r["ok"]) if r["locked"] else "", f"{vx:.0f}" if r["locked"] else "", f"{vy:.0f}" if r["locked"] else ""])
        time.sleep(0.005)
    drone.emergency(); time.sleep(1.6)                   # motors off
    with drone.lock:
        drone.sticks.update(roll=128, pitch=128, yaw=128, thr=0)
    vw.release()
    if not ref_id:
        note("manual: never locked (no sharp frame after ARM)")
    note(f"manual end: {end} | {label(p)} | black box: {out}")
    return end, out
