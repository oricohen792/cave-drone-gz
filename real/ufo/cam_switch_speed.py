"""How fast does the WIFI-UFO drone switch between its front and belly camera? Motors stay off.

Drone flat on the floor, console connected (:8765). Reads the console's /stream frame by frame, sends 06 01 (belly:
dark, the lens is on the floor) and 06 02 (front: bright), and times from the command to the first frame of the
other camera (mean brightness crosses the middle). Also reports the longest frame gap during the switch.
Ends on the front camera.

Result 2026-12-15 ~18:20 (drone flat on the floor, 19 fps): every switch takes 1.7-1.8 s (median 1.8 s), and the
video STOPS for that whole time (longest frame gap 1.66-1.78 s). So the two cameras cannot be alternated in flight:
pick one before takeoff.
"""
import socket, threading, time, urllib.request

import cv2
import numpy as np

DRONE = ("192.168.1.1", 7099)
frames = []          # (t, brightness)
stop = False


def reader():
    with urllib.request.urlopen("http://localhost:8765/stream", timeout=5) as r:
        buf = b""
        while not stop:
            buf += r.read(2048)
            while True:
                a = buf.find(b"\xff\xd8")
                b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
                if a < 0 or b < 0:
                    break
                img = cv2.imdecode(np.frombuffer(buf[a:b + 2], np.uint8), cv2.IMREAD_GRAYSCALE)
                buf = buf[b + 2:]
                if img is not None:
                    frames.append((time.time(), float(img.mean())))


def send(cmd):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.sendto(bytes(cmd), DRONE)
    s.close()


def wait_level(t0, want_dark, mid, timeout=4.0):
    while time.time() - t0 < timeout:
        for t, v in list(frames):
            if t > t0 and ((v < mid) if want_dark else (v > mid)):
                return t - t0
        time.sleep(0.005)
    return None


def max_gap(t0, t1):
    ts = [t for t, _ in frames if t0 - 0.2 <= t <= t1 + 0.2]
    return max((b - a for a, b in zip(ts, ts[1:])), default=None)


if __name__ == "__main__":
    threading.Thread(target=reader, daemon=True).start()
    t = time.time()
    while len(frames) < 10 and time.time() - t < 10:
        time.sleep(0.1)
    send([6, 2]); time.sleep(2.5)
    front = np.mean([v for t, v in frames[-10:]])
    send([6, 1]); time.sleep(2.5)
    belly = np.mean([v for t, v in frames[-10:]])
    mid = (front + belly) / 2
    n0 = len(frames); time.sleep(1.0)
    print(f"brightness front {front:.0f}, belly {belly:.0f}, fps {len(frames) - n0}")
    if abs(front - belly) < 20:
        send([6, 2]); print("cameras look alike: is the drone flat on the floor?"); raise SystemExit
    res = []
    for i in range(6):
        to_belly = i % 2 == 1
        t0 = time.time()
        send([6, 1] if to_belly else [6, 2])
        d = wait_level(t0, to_belly, mid)
        time.sleep(1.0)
        g = max_gap(t0, t0 + (d or 1.0))
        res.append(d)
        print(f"{'-> belly' if to_belly else '-> front'}: {d * 1000:.0f} ms" if d else "no switch seen",
              f"(longest frame gap {g * 1000:.0f} ms)" if g else "")
        time.sleep(0.5)
    send([6, 2]); time.sleep(1.0)   # leave it on the front camera
    stop = True
    ok = [r for r in res if r]
    if ok:
        print(f"switch: median {np.median(ok) * 1000:.0f} ms, min {min(ok) * 1000:.0f}, max {max(ok) * 1000:.0f}")
