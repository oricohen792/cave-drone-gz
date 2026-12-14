"""Run option "hop": fixed motors, one second up, then down. No picture analysis at all, no takeoff program.

1. ARM by the throttle gesture that works (Yaron's, 14/12): throttle 0 for 1 s, 255 for 0.35 s, 128 for 1 s.
2. Throttle fixed at 128 + HOP_THR for HOP_S seconds, every other channel at center (up).
3. Throttle 0 for DOWN_S seconds (down), then motors off.
The video is only filmed, and the black box has only what was sent (t, phase, roll, pitch, thr, yaw).
SPACE = motors off at any moment. Its own file = its own commit.
"""
import csv, os, time

import cv2

from rise10 import note

HERE = os.path.dirname(os.path.abspath(__file__))
ARM = [("arm_low", 0, 1.0), ("arm_high", 255, 0.35), ("arm_center", 128, 1.0)]   # absolute throttle bytes
HOP_THR = 40          # +40 over center lifted it in Yaron's flights today
# 14/12 14:2x (Ori): in the second up it went right and forward at 45 degrees, about half a meter -> a fixed push
# the other way, equal on both: roll left, pitch back. (pitch back = below 128, as Yaron's lean-back; roll left = below
# 128 by the usual convention, not yet measured on this drone)
HOP_ROLL = -15
HOP_PITCH = -15
HOP_S = 1.0
DOWN_S = 1.5


def fly(drone, video, msvcrt):
    out = os.path.join(HERE, "flights", time.strftime("%Y%m%d-%H%M%S") + "-hop")
    os.makedirs(os.path.join(out, "frames"))
    log = csv.writer(open(os.path.join(out, "log.csv"), "w", newline=""))
    log.writerow("t phase ok x y s n rekeys roll pitch thr yaw".split())
    vw = cv2.VideoWriter(os.path.join(out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
    steps = ARM + [("up", 128 + HOP_THR, HOP_S), ("down", 0, DOWN_S)]
    tilt = {"up": (128 + HOP_ROLL, 128 + HOP_PITCH)}
    note(f"hop: ARM (throttle 0, 255, 128), then throttle +{HOP_THR} with roll {HOP_ROLL:+d} pitch {HOP_PITCH:+d} for {HOP_S}s, "
         f"then throttle 0 for {DOWN_S}s, motors off. No picture analysis.")
    t0, last, frame_i, reason = time.time(), None, 0, None
    for name, thr, dur in steps:
        with drone.lock:
            drone.active = True
            r, p = tilt.get(name, (128, 128))
            drone.sticks.update(roll=r, pitch=p, yaw=128, thr=thr)
        note(f"hop: {name} thr={thr} roll={r} pitch={p} at t={time.time() - t0:.2f}s")
        ts = time.time()
        while time.time() - ts < dur:
            if msvcrt is not None and msvcrt.kbhit():
                if msvcrt.getch() == b" ":
                    drone.emergency(); note("SPACE: motors off"); time.sleep(1.6); vw.release()
                    return "stop", out
                reason = "key: land"
            fr = video.frame
            if fr is not None and fr is not last:
                last = fr
                small = cv2.resize(fr, (320, 240))
                vw.write(small)
                frame_i += 1
                t = time.time() - t0
                cv2.imwrite(os.path.join(out, "frames", f"{frame_i:05d}_t{t:07.2f}.jpg"), small)
                if frame_i == 1:
                    cv2.imwrite(os.path.join(out, "reference.jpg"), small)
                log.writerow([f"{t:.2f}", name, "", "", "", "", "", "", r - 128, p - 128, thr - 128, 0])
            time.sleep(0.01)
            if reason:
                break
        if reason:
            break
    with drone.lock:
        drone.sticks.update(roll=128, pitch=128, yaw=128, thr=0)
    time.sleep(0.5)
    drone.emergency(); time.sleep(1.6)
    vw.release()
    end = reason or "hop done"
    note(f"hop end: {end} | black box: {out}")
    return end, out
