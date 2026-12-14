"""Run option "manual": the values Ori sets on the page, fixed for the whole flight. The picture is only watched (carpet lock).

1. ARM by the throttle gesture that works (throttle 0 for 1 s, 255 for 0.35 s, 128 for 1 s).
2. For `secs` seconds: throttle 128+thr, roll 128+roll, pitch 128+pitch, yaw 128+yaw (fixed, set on the page).
3. Slow descent (no land flag): the same roll / pitch / yaw; the throttle goes from the fixed value to `dthr` (a gentle
   sink) over 0.5 s, then holds `dthr` for `down` seconds (the climb stops, then it comes down), then motors off.
Picture: watched only (carpetlock), never moves a stick: from the end of ARM, the first sharp frame (in the air) is the
reference and its center the lock point; the video shows a green crosshair on that point as it moves, the black box has
its x / y / s / rot / n. SPACE = motors off at any moment. Its own file = its own commit.
"""
import csv, os, time

import cv2

from rise10 import note
import carpetlock

HERE = os.path.dirname(os.path.abspath(__file__))
ARM = [("arm_low", 0, 1.0), ("arm_high", 255, 0.35), ("arm_center", 128, 1.0)]   # absolute throttle bytes
DOWN_S = 3.0           # default: how long it holds the slow-descent throttle before the motors are cut
DESC_THR = -30         # default slow-descent throttle (offset from center); lower = sinks faster
RAMP_S = 0.5           # from the fixed throttle to the descent throttle
# No limits of our own (Ori): only the channel's own range (byte 0..255 = offset -128..127) and a positive time
LIMITS = dict(thr=(-128, 127), roll=(-128, 127), pitch=(-128, 127), yaw=(-128, 127), secs=(0.05, 1e9), down=(0.0, 1e9), dthr=(-128, 127))


def clean(params):
    """The page's values, clamped to safe limits."""
    out = {}
    for k, (lo, hi) in LIMITS.items():
        try:
            v = float(params.get(k, {"secs": 1.0, "down": DOWN_S, "dthr": DESC_THR}.get(k, 0)))
        except (TypeError, ValueError):
            v = {"secs": 1.0, "down": DOWN_S, "dthr": DESC_THR}.get(k, 0.0)
        v = max(lo, min(hi, v))
        out[k] = round(v, 2) if k in ("secs", "down") else int(round(v))
    return out


def label(p):
    return (f"thr {p['thr']:+d}  roll {p['roll']:+d}  pitch {p['pitch']:+d}  yaw {p['yaw']:+d}  {p['secs']:g} s"
            f"  descent thr {p.get('dthr', DESC_THR):+d} for {p.get('down', DOWN_S):g} s")


def fly(drone, video, msvcrt, params):
    p = clean(params)
    out = os.path.join(HERE, "flights", time.strftime("%Y%m%d-%H%M%S") + "-manual")
    os.makedirs(os.path.join(out, "frames"))
    log = csv.writer(open(os.path.join(out, "log.csv"), "w", newline=""))
    log.writerow("t phase ok x y s n rekeys roll pitch thr yaw sharp rot".split())
    lock = carpetlock.CarpetLock()
    vw = cv2.VideoWriter(os.path.join(out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
    steps = [(n, dict(thr=t)) for n, t, _ in ARM]
    durs = [d for _, _, d in ARM]
    steps.append(("fixed", dict(thr=128 + p["thr"], roll=128 + p["roll"], pitch=128 + p["pitch"], yaw=128 + p["yaw"])))
    durs.append(p["secs"])
    # slow descent: same roll / pitch / yaw; throttle to the descent value in 0.1 s steps, then hold it
    keep = dict(roll=128 + p["roll"], pitch=128 + p["pitch"], yaw=128 + p["yaw"])
    a, b, n = 128 + p["thr"], max(0, min(255, 128 + p["dthr"])), int(round(RAMP_S / 0.1))
    for i in range(1, n + 1):
        steps.append((f"down {i}/{n}", dict(thr=int(round(a + (b - a) * i / n)), **keep)))
        durs.append(0.1)
    if p["down"] > 0:
        steps.append(("descent", dict(thr=b, **keep)))
        durs.append(p["down"])
    note(f"manual: ARM, then fixed {label(p)}; then throttle to {p['dthr']:+d} over {RAMP_S}s and held {p['down']:g}s "
         f"with the same roll/pitch/yaw (no land flag), then motors off. Picture: carpet lock watched only (no stick from it).")
    t0, last, frame_i, reason = time.time(), None, 0, None
    for (name, st), dur in zip(steps, durs):
        sticks = dict(roll=st.get("roll", 128), pitch=st.get("pitch", 128), yaw=st.get("yaw", 128), thr=st["thr"])
        with drone.lock:
            drone.active = True
            drone.sticks.update(**sticks)
        if not name.startswith("down ") or name.endswith("/1") or name.split("/")[0].endswith(" 1"):
            note(f"manual: {name} {sticks} at t={time.time() - t0:.2f}s")
        ts = time.time()
        while time.time() - ts < dur and not reason:
            if msvcrt is not None and msvcrt.kbhit():
                if msvcrt.getch() == b" ":
                    drone.emergency(); note("SPACE: motors off"); time.sleep(1.6); vw.release()
                    return "stop", out
                reason = "key: land"
            fr = video.frame
            if fr is not None and fr is not last:
                last = fr
                small = cv2.resize(fr, (320, 240))
                frame_i += 1
                t = time.time() - t0
                cv2.imwrite(os.path.join(out, "frames", f"{frame_i:05d}_t{t:07.2f}.jpg"), small)
                r = lock.update(small, t) if not name.startswith("arm") else \
                    dict(locked=False, ok=False, sharp=carpetlock.sharpness(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)), x=None, y=None, s=None, rot=None, n=0)
                if r.get("just_locked"):
                    ref = small.copy()
                    cv2.drawMarker(ref, (160, 120), (0, 255, 0), cv2.MARKER_CROSS, 36, 2)
                    cv2.circle(ref, (160, 120), 18, (0, 255, 0), 2)
                    cv2.imwrite(os.path.join(out, "reference.jpg"), ref)
                    note(f"manual: locked on the carpet at t={t:.2f}s (sharpness {r['sharp']:.0f}, {r['n']} features)")
                vw.write(carpetlock.draw(small.copy(), r))
                f1 = lambda v, d=1: "" if v is None else f"{v:.{d}f}"
                log.writerow([f"{t:.2f}", name, int(r["ok"]) if r["locked"] else "", f1(r["x"]), f1(r["y"]), f1(r["s"], 3), r["n"] or "", "",
                              sticks["roll"] - 128, sticks["pitch"] - 128, sticks["thr"] - 128, sticks["yaw"] - 128,
                              f"{r['sharp']:.0f}", f1(r["rot"])])
            time.sleep(0.01)
        if reason:
            break
    drone.emergency(); time.sleep(1.6)                   # motors off right after the fixed seconds
    with drone.lock:
        drone.sticks.update(roll=128, pitch=128, yaw=128, thr=0)
    vw.release()
    if lock.ref is None:
        note("manual: never locked (no sharp frame after ARM)")
    end = reason or "done"
    note(f"manual end: {end} | {label(p)} | black box: {out}")
    return end, out
