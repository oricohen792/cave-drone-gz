"""Is the TV in the picture? Pre-flight check (Ori: "if you don't recognize the TV, don't take off").

A TV here = a wide rectangle (aspect 1.3..2.3) with a dark bezel and a brighter screen inside, covering at least
~2 % of the frame. Feature matching against a reference failed (the screen content changes all the time and the
viewpoint differs), so this looks for the shape instead.
"""
import cv2
import numpy as np


class TVCheck:
    def __init__(self, min_area=0.02):
        self.min_area = min_area

    def check(self, frame):
        """-> (seen, score, centre (x, y) or None, box (x, y, w, h) or None).
        The TV = a big dark, wide, rectangular blob that is much darker than what is around it (the screen shows a
        dark picture with bright spots in this room; it may be cut by the frame edge)."""
        h, w = frame.shape[:2]
        g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        best = (False, 0.0, None, None)
        for thr in (50, 70, 90):
            dark = cv2.morphologyEx((g < thr).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            cs, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cs:
                x, y, bw, bh = cv2.boundingRect(c)
                if bw * bh < self.min_area * w * h or bh < 12 or bw > 0.97 * w:
                    continue
                if not 1.2 <= bw / bh <= 3.5:
                    continue
                # the bezel: each side strip of the box is mostly dark (a side cut by the frame edge counts as dark);
                # the screen inside may be bright
                d = dark[y:y + bh, x:x + bw] > 0
                k = 4
                sides = [d[:k].mean() if y > 0 else 1.0, d[-k:].mean() if y + bh < h else 1.0,
                         d[:, :k].mean() if x > 0 else 1.0, d[:, -k:].mean() if x + bw < w else 1.0]
                real = [s_ for s_, cut in zip(sides, [y > 0, y + bh < h, x > 0, x + bw < w]) if cut]
                if len(real) < 2 or min(sides) < 0.55:
                    continue
                score = float(np.mean(sides)) * min(1.0, bw * bh / (0.1 * w * h))
                if score > best[1]:
                    best = (True, score, (x + bw / 2, y + bh / 2), (x, y, bw, bh))
        return best


if __name__ == "__main__":
    import sys
    tc = TVCheck()
    for p in sys.argv[1:]:
        r = tc.check(cv2.imread(p))
        print(p.split("/")[-1], r[0], round(r[1], 1), r[3])
