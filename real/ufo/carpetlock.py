"""Lock onto a point on the carpet (camera looking down) and follow it. Watching only: it never moves a stick.

- Waits for a sharp picture (the drone is in the air: on the floor the camera is too close and everything is blurred).
- The first sharp frame is the origin; the lock point is the center of that frame.
- Every next frame, two measurements of where the origin point is now:
    chain: LK optical flow from the previous good frame (50 ms apart: small change, works even a bit blurred), added to
           the position so far;
    ref:   ORB features matched to the current reference picture (no build-up of error, but needs overlap).
  A strong ref match wins (it also cancels the chain's drift); otherwise the chain; otherwise a weak ref match.
- Re-anchor: when the ref match gets weak, the current good frame becomes the new reference, keeping the position
  measured so far, so the point is still the ORIGIN point (no new (0,0)).
- Jump check: a position too far from where the point should be (last position + speed) is a wrong match: rejected.
x / y = where the origin point is now minus the frame center (pixels of the 320x240 frame), s = size vs the origin
(>1 = closer to the carpet), rot = rotation in degrees. All transforms map origin-frame pixels to current-frame pixels.
"""
import math

import cv2
import numpy as np

SHARP_LOCK = 40.0      # Laplacian variance of the 320x240 gray frame: floor ~2, in the air 40-200 (60 waited 1.4 s at 19:09)
MIN_INLIERS = 12
REF_STRONG = 40        # a ref match with this many inliers wins over the chain
CHAIN_MIN = 25
CHAIN_SHARP = 30.0     # frame-to-frame tracking only on frames at least this sharp (on smeared frames it follows the streaks)
REANCHOR_BELOW = 30    # ref inliers under this (and a good frame) -> this frame becomes the new reference
JUMP_PX = 30.0         # allowed distance from the predicted position (+ 0.5 * speed * dt)
C = np.array([159.5, 119.5, 1.0])


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _h(M):
    return np.vstack([M, [0.0, 0.0, 1.0]])


class CarpetLock:
    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=600, fastThreshold=10)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref = None          # (gray, keypoints, descriptors) of the current reference picture
        self.T_ref = None        # origin -> reference picture
        self.T = None            # origin -> last good frame
        self.prev = None         # (gray, points) of the last good frame, for the chain
        self.last = None         # (t, px, py) of the last good measurement
        self.v = np.zeros(2)
        self.reanchors = 0
        self.ref_img = None
        self.lock_t = None

    def _ref_match(self, g, kp, des):
        if des is None or len(kp) < MIN_INLIERS:
            return None, 0
        m = self.bf.match(self.ref[2], des)
        if len(m) < MIN_INLIERS:
            return None, 0
        a = np.float32([self.ref[1][k.queryIdx].pt for k in m])
        b = np.float32([kp[k.trainIdx].pt for k in m])
        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        if M is None or inl is None or int(inl.sum()) < MIN_INLIERS:
            return None, 0
        return _h(M) @ self.T_ref, int(inl.sum())

    def _chain(self, g):
        if self.prev is None or self.prev[1] is None or len(self.prev[1]) < CHAIN_MIN:
            return None, 0
        p0 = self.prev[1]
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev[0], g, p0, None, winSize=(21, 21), maxLevel=3)
        if p1 is None:
            return None, 0
        ok = st.ravel() == 1
        if ok.sum() < CHAIN_MIN:
            return None, 0
        M, inl = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if M is None or inl is None or int(inl.sum()) < CHAIN_MIN:
            return None, 0
        return _h(M) @ self.T, int(inl.sum())

    def _keep(self, g, T, t, kp=None, des=None, sh=0.0, n_ref=0):
        self.T = T
        self.prev = (g, cv2.goodFeaturesToTrack(g, 300, 0.01, 6))
        if self.ref is not None and n_ref < REANCHOR_BELOW and sh >= SHARP_LOCK and des is not None and len(kp) >= 60:
            self.ref, self.T_ref = (g, kp, des), T.copy()
            self.reanchors += 1

    def update(self, img, t):
        """-> dict(locked, ok, sharp, x, y, s, rot, n, px, py, method) for this frame (320x240 BGR)."""
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sh = sharpness(g)
        out = dict(locked=self.ref is not None, ok=False, sharp=sh, x=None, y=None, s=None, rot=None, n=0, px=None, py=None,
                   method="")
        kp, des = self.orb.detectAndCompute(g, None)
        if self.ref is None:
            if sh < SHARP_LOCK or des is None or len(kp) < 60:
                return out
            self.ref, self.T_ref, self.ref_img, self.lock_t = (g, kp, des), np.eye(3), img.copy(), t
            self._keep(g, np.eye(3), t)
            self.last = (t, C[0], C[1])
            out.update(locked=True, ok=True, x=0.0, y=0.0, s=1.0, rot=0.0, n=len(kp), px=C[0], py=C[1], just_locked=True,
                       method="lock")
            return out
        T_r, n_r = self._ref_match(g, kp, des)
        T_c, n_c = self._chain(g) if sh >= CHAIN_SHARP else (None, 0)
        if T_r is not None and n_r >= REF_STRONG:
            T, n, how = T_r, n_r, "ref"
        elif T_c is not None:
            T, n, how = T_c, n_c, "chain"
        elif T_r is not None:
            T, n, how = T_r, n_r, "ref-weak"
        else:
            out["method"] = "none"
            return out
        px, py, _ = T @ C
        s = math.hypot(T[0, 0], T[1, 0])
        if not (0.5 < s < 2.0):
            out["method"] = how + " bad-scale"
            return out
        # jump check: where should the point be now?
        lt, lx, ly = self.last
        dt = max(0.02, t - lt)
        ex, ey = lx + self.v[0] * dt, ly + self.v[1] * dt
        # the longer since the last good frame, the less we know where it should be (300 px/s more per second of gap)
        if math.hypot(px - ex, py - ey) > JUMP_PX + 0.5 * float(np.hypot(*self.v)) * dt + 300.0 * max(0.0, dt - 0.1):
            out["method"] = how + " jump-rejected"
            return out
        nv = np.array([(px - lx) / dt, (py - ly) / dt])
        self.v = 0.6 * self.v + 0.4 * nv
        self.last = (t, px, py)
        self._keep(g, T, t, kp, des, sh, n_r)
        rot = math.degrees(math.atan2(T[1, 0], T[0, 0]))
        out.update(ok=True, x=float(px - C[0]), y=float(py - C[1]), s=float(s), rot=float(rot), n=int(n), px=float(px),
                   py=float(py), method=how)
        return out


def draw(img, r):
    """Green crosshair + ring on the lock point (grey 'searching' before the lock, red 'lost' when no match)."""
    h, w = img.shape[:2]
    if not r["locked"]:
        cv2.putText(img, f"searching sharp {r['sharp']:.0f}/{SHARP_LOCK:.0f}", (4, h - 6), 0, 0.42, (200, 200, 200), 1)
        return img
    if not r["ok"]:
        cv2.putText(img, "LOCK LOST " + r.get("method", ""), (4, h - 6), 0, 0.5, (0, 0, 255), 2)
        return img
    px, py = int(round(r["px"])), int(round(r["py"]))
    cv2.line(img, (w // 2, h // 2), (px, py), (0, 200, 255), 1)
    cv2.drawMarker(img, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 10, 1)
    rad = int(round(18 * r["s"]))
    cv2.circle(img, (px, py), rad, (0, 255, 0), 2)
    cv2.drawMarker(img, (px, py), (0, 255, 0), cv2.MARKER_CROSS, 2 * rad, 2)
    cv2.putText(img, f"LOCK x{r['x']:+.0f} y{r['y']:+.0f} s{r['s']:.2f} n{r['n']} {r.get('method', '')}", (4, h - 6), 0, 0.4,
                (0, 255, 0), 1)
    return img
