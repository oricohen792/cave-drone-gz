"""Hold position from the front camera only: how the picture moved since a reference frame.

ORB features of the reference frame are matched in each new frame; a similarity transform (shift + scale +
rotation, RANSAC) gives:
  tx > 0: the picture moved right  -> the drone drifted left (or turned left)  -> roll right
  ty > 0: the picture moved down   -> the drone climbed                         -> throttle down
  s  > 1: the picture grew         -> the drone came closer (forward)           -> pitch back
The drone sends no telemetry, so this is the only feedback it has. Run this file on a video to test it.
"""
import cv2
import numpy as np


class VisionHold:
    def __init__(self, k_xy=0.8, k_s=300.0, kd=0.08, dead_px=4, limit=30):
        self.orb = cv2.ORB_create(600, fastThreshold=10)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.k_xy, self.k_s, self.kd, self.dead, self.limit = k_xy, k_s, kd, dead_px, limit
        self.ref = None
        self.prev = None          # previous (tx, ty, s) for the damping term
        self.last = dict(ok=False, tx=0.0, ty=0.0, s=1.0, n=0)

    def set_ref(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(g, None)
        self.ref = (kp, des, g.shape) if des is not None and len(kp) >= 40 else None
        self.prev = None
        return self.ref is not None

    def measure(self, frame):
        if self.ref is None:
            return dict(ok=False, tx=0.0, ty=0.0, s=1.0, n=0)
        kp0, des0, (h, w) = self.ref
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(g, None)
        if des is None or len(kp) < 20:
            return dict(ok=False, tx=0.0, ty=0.0, s=1.0, n=0)
        m = self.bf.match(des0, des)
        if len(m) < 20:
            return dict(ok=False, tx=0.0, ty=0.0, s=1.0, n=len(m))
        a = np.float32([kp0[x.queryIdx].pt for x in m])
        b = np.float32([kp[x.trainIdx].pt for x in m])
        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        n = int(inl.sum()) if inl is not None else 0
        if M is None or n < 15:
            return dict(ok=False, tx=0.0, ty=0.0, s=1.0, n=n)
        s = float(np.hypot(M[0, 0], M[1, 0]))
        c = np.array([w / 2, h / 2, 1.0])
        cx, cy = M @ c                      # where the reference frame's centre is now
        return dict(ok=True, tx=float(cx - w / 2), ty=float(cy - h / 2), s=s, n=n)

    def correction(self, frame, dt=0.05):
        """-> (roll, pitch, throttle) offsets from 128, plus the measurement."""
        r = self.measure(frame)
        self.last = r
        if not r["ok"]:
            self.prev = None
            return (0, 0, 0), r
        dz = lambda v: 0.0 if abs(v) < self.dead else v - np.sign(v) * self.dead
        ex, ey, es = dz(r["tx"]), dz(r["ty"]), (r["s"] - 1.0) if abs(r["s"] - 1.0) > 0.02 else 0.0
        dx = dy = ds = 0.0
        if self.prev is not None:
            dx, dy, ds = ((r["tx"] - self.prev[0]) / dt, (r["ty"] - self.prev[1]) / dt, (r["s"] - self.prev[2]) / dt)
        self.prev = (r["tx"], r["ty"], r["s"])
        clamp = lambda v: int(max(-self.limit, min(self.limit, v)))
        roll = clamp(self.k_xy * ex + self.kd * dx)
        thr = clamp(-(self.k_xy * ey + self.kd * dy))
        pitch = clamp(-(self.k_s * es + self.kd * 20 * ds))
        return (roll, pitch, thr), r


if __name__ == "__main__":
    import sys
    cap = cv2.VideoCapture(sys.argv[1])
    vh, i = VisionHold(), 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i == 0:
            vh.set_ref(f)
        (roll, pitch, thr), r = vh.correction(f)
        if i % 10 == 0:
            print(f"frame {i:4d}  ok={r['ok']!s:5} n={r['n']:3d}  tx={r['tx']:6.1f} ty={r['ty']:6.1f} s={r['s']:.3f}"
                  f"  -> roll {roll:+3d} pitch {pitch:+3d} thr {thr:+3d}")
        i += 1
