"""Lock onto a point on the carpet (camera looking down) and follow it. Watching only: it never moves a stick.

- Waits for a sharp picture (the drone is in the air: on the floor the camera is too close and everything is blurred).
- The first sharp frame is the reference; the lock point is the center of that frame.
- Every next frame: ORB features matched to the reference, a similarity fit (shift + rotation + size) with RANSAC,
  and the lock point carried into the current frame. x / y = where the point is now minus the frame center (pixels of
  the 320x240 frame), s = size vs the reference (>1 = closer to the carpet), rot = rotation in degrees.
"""
import math

import cv2
import numpy as np

SHARP_LOCK = 60.0      # Laplacian variance of the 320x240 gray frame: floor ~2, in the air 50-200
MIN_INLIERS = 12


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class CarpetLock:
    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=600, fastThreshold=10)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref = None          # (gray, keypoints, descriptors)
        self.ref_img = None
        self.lock_t = None

    def update(self, img, t):
        """-> dict(locked, ok, sharp, x, y, s, rot, n, px, py) for this frame (320x240 BGR)."""
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sh = sharpness(g)
        out = dict(locked=self.ref is not None, ok=False, sharp=sh, x=None, y=None, s=None, rot=None, n=0, px=None, py=None)
        if self.ref is None:
            if sh < SHARP_LOCK:
                return out
            kp, des = self.orb.detectAndCompute(g, None)
            if des is None or len(kp) < 60:
                return out
            self.ref, self.ref_img, self.lock_t = (g, kp, des), img.copy(), t
            h, w = g.shape
            out.update(locked=True, ok=True, x=0.0, y=0.0, s=1.0, rot=0.0, n=len(kp), px=w / 2, py=h / 2, just_locked=True)
            return out
        kp, des = self.orb.detectAndCompute(g, None)
        if des is None or len(kp) < MIN_INLIERS:
            return out
        m = self.bf.match(self.ref[2], des)
        if len(m) < MIN_INLIERS:
            return out
        a = np.float32([self.ref[1][k.queryIdx].pt for k in m])
        b = np.float32([kp[k.trainIdx].pt for k in m])
        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        if M is None or inl is None or int(inl.sum()) < MIN_INLIERS:
            return out
        h, w = g.shape
        cx, cy = w / 2, h / 2
        px, py = M @ np.array([cx, cy, 1.0])
        s = math.hypot(M[0, 0], M[1, 0])
        rot = math.degrees(math.atan2(M[1, 0], M[0, 0]))
        if not (0.5 < s < 2.0):
            return out
        out.update(ok=True, x=float(px - cx), y=float(py - cy), s=float(s), rot=float(rot), n=int(inl.sum()), px=float(px), py=float(py))
        return out


def draw(img, r):
    """Green crosshair + ring on the lock point (grey 'searching' before the lock, red 'lost' when no match)."""
    h, w = img.shape[:2]
    if not r["locked"]:
        cv2.putText(img, f"searching sharp {r['sharp']:.0f}/{SHARP_LOCK:.0f}", (4, h - 6), 0, 0.42, (200, 200, 200), 1)
        return img
    if not r["ok"]:
        cv2.putText(img, "LOCK LOST", (4, h - 6), 0, 0.5, (0, 0, 255), 2)
        return img
    px, py = int(round(r["px"])), int(round(r["py"]))
    cv2.line(img, (w // 2, h // 2), (px, py), (0, 200, 255), 1)
    cv2.drawMarker(img, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 10, 1)
    rad = int(round(18 * r["s"]))
    cv2.circle(img, (px, py), rad, (0, 255, 0), 2)
    cv2.drawMarker(img, (px, py), (0, 255, 0), cv2.MARKER_CROSS, 2 * rad, 2)
    cv2.putText(img, f"LOCK x{r['x']:+.0f} y{r['y']:+.0f} s{r['s']:.2f} rot{r['rot']:+.0f} n{r['n']}", (4, h - 6), 0, 0.42, (0, 255, 0), 1)
    return img
