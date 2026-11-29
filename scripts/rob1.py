"""rob1.py: Rob1, the autonomous tunnel drone's logic (one file, used by every run: the TAKE
CONTROL button in keyboard_fly.py, the 10 tests, the long winding tunnel).

Rob1 has no map and no GPS. It sees only 11 noisy range readings, 50 times a second:
    dist_front, dist_left, dist_right             horizontal, from the body centre (m)
    dist_front_left/back_left/back_right/front_right   the 45 deg diagonals
    floor_dist, ceil_dist                         rotor-to-floor / rotor-to-ceiling (m)
Every reading goes through a short median filter (kills spurious short readings, bridges
dropouts up to 0.3 s). PX4 does the flying: Rob1 sends a body-frame velocity (forward, right,
down) and a yaw rate, PX4 (EKF2 on optical flow + downward lidar) holds them.

What it does, in order of priority:
  1. climb     : take off to the cruise height (rotors ~0.6 m above the floor)
  2. height    : keep the rotors at min(0.6 m, half-way between floor and ceiling); a low
                 ceiling pulls it down, a step in the floor pushes it up (only once it is over it)
  3. centre    : steer toward the middle, sideways speed ~ (left - right) / 2
  4. heading   : keep the nose along the walls. On a straight wall the two diagonals of one side
                 give the heading error psi: tan(psi) = (back - front) / (back + front); used only
                 when the left and right walls agree (a step or opening fools one side)
  5. speed     : 1 m/s; 0.35 m/s where narrow (< 1.4 m) or narrowing ahead; slows down near
                 something ahead and while off-centre or turned
  6. corners   : something ahead + one front diagonal much longer = the tunnel turns that way:
                 go on to ~1 m from the wall ahead, turn in place until the new corridor is
                 straight ahead (diagonals equal), then go on
  7. obstacle  : something close ahead but both front diagonals long = a pillar, not a wall:
                 side-step toward the side with more room
  8. one side  : a front diagonal much shorter on one side only (a bulge / box on one wall):
                 drift away from it before it is alongside
  9. finish    : a wall ahead (front and both front diagonals short) for 1 s, after flying
                 most of the way -> land
"""
import math
import time
from collections import deque


def ok(v):
    return v is not None and v == v and v >= 0


def clip(v, lo, hi):
    return max(lo, min(hi, v))


class Filtered:
    """Median of the last valid readings; a dropout keeps the last value for up to `hold` s."""

    def __init__(self, n=5, hold=0.3):
        self.buf, self.n, self.hold, self.t_ok = deque(maxlen=n), n, hold, 0.0

    def update(self, v, now):
        if ok(v):
            self.buf.append(v)
            self.t_ok = now
        elif now - self.t_ok > self.hold:
            self.buf.clear()
        if not self.buf:
            return float("nan")
        s = sorted(self.buf)
        return s[len(s) // 2]


KEYS = ["dist_front", "dist_left", "dist_right", "dist_front_left", "dist_back_left",
        "dist_back_right", "dist_front_right", "floor_dist", "ceil_dist"]


class Rob1:
    NAME = "Rob1"

    def __init__(self, vmax=1.0, vnarrow=0.35, cruise=0.6, stop=1.2, min_dist=20.0):
        self.vmax, self.vnarrow, self.cruise = vmax, vnarrow, cruise
        self.stop, self.min_dist = stop, min_dist
        self.reset()

    def reset(self):
        self.phase = "climb"
        self.f = {k: Filtered() for k in KEYS}
        self.yaw_rate = 0.0
        self.psi = float("nan")
        self.t_wall_ahead = None
        self.mode = "follow"
        self.turn_dir, self.turn_done, self.t_last = 0, 0.0, 0.0
        self.avoid_dir, self.avoid_until = 0, 0.0
        self.peek, self.peeked, self.wall_seen = None, False, False
        self.t_clear = None

    @staticmethod
    def _psi(front, back):
        """Heading error from one side's two diagonals (rad), NaN if unusable."""
        if not (ok(front) and ok(back)):
            return float("nan")
        p = math.atan2(back - front, back + front)
        return p if abs(p) < 0.5 else float("nan")   # a corner / step, not one straight wall

    def step(self, v, flown, now=None):
        """v: dict of raw sensor readings; flown: metres travelled since the start.
        Returns (vx_forward, vy_right, vz_down, phase, narrow); the yaw rate is self.yaw_rate."""
        now = time.time() if now is None else now
        r = {k: self.f[k].update(v.get(k), now) for k in KEYS}
        dl, dr, df = r["dist_left"], r["dist_right"], r["dist_front"]
        fl, ce = r["floor_dist"], r["ceil_dist"]
        width = dl + dr if ok(dl) and ok(dr) else float("nan")
        narrow = ok(width) and width < 1.4

        # heading: left wall psi > 0 = nose toward the left wall -> turn right (+ yaw rate)
        pl = self._psi(r["dist_front_left"], r["dist_back_left"])
        pr = self._psi(r["dist_front_right"], r["dist_back_right"])
        pr = -pr if pr == pr else pr          # right wall: nose toward it = turned right
        # trust it only when BOTH walls agree: at a step / opening the front diagonals hit the
        # step face on both sides, which gives opposite errors (and once turned the drone into
        # the corner of the narrow section)
        agree = pl == pl and pr == pr and abs(pl - pr) < 0.12
        self.psi = (pl + pr) / 2 if agree else float("nan")
        self.yaw_rate = clip(1.5 * self.psi, -0.5, 0.5) if agree else 0.0
        turned = abs(self.psi) if agree else 0.0
        # a narrowing / obstacle ahead: a front diagonal much shorter than its straight wall
        # would give (side distance x sqrt 2) -> slow down before going in
        narrowing = any(ok(d) and ok(side) and d < 0.75 * side * math.sqrt(2)
                        for d, side in ((r["dist_front_left"], dl), (r["dist_front_right"], dr)))

        target_h = self.cruise
        if ok(fl) and ok(ce):
            target_h = min(self.cruise, (fl + ce) / 2)
        vz = -clip(1.5 * (target_h - fl), -0.4, 0.5) if ok(fl) else -0.3

        # side distances measured at an angle are longer by 1/cos(psi): same for both, so the
        # centring error (left - right) / 2 stays right to first order
        e = (dl - dr) / 2 if ok(dl) and ok(dr) else 0.0
        lim = 0.25 if narrow else 0.5
        vy = -clip(1.4 * e, -lim, lim)

        vx = 0.0
        if self.phase == "climb":
            if ok(fl) and fl > target_h - 0.08:
                self.phase = "cruise"
        elif self.phase == "cruise":
            vx = self.vnarrow if (narrow or narrowing) else self.vmax
            # a wall ahead = the front ray and both front diagonals short (not one side wall)
            near = self.stop + 0.1
            diag = near * math.sqrt(2) + 0.3
            wall_ahead = (ok(df) and df < near and turned < 0.2
                          and ok(r["dist_front_left"]) and r["dist_front_left"] < diag
                          and ok(r["dist_front_right"]) and r["dist_front_right"] < diag)
            if ok(df) and turned < 0.2:
                vx = min(vx, max(0.0, 0.6 * (df - self.stop)))
            vx *= clip(1 - abs(e) / 0.35, 0.3, 1.0) * clip(1 - turned / 0.3, 0.2, 1.0)

            # corners: something ahead and one front diagonal much longer -> the tunnel turns
            # that way: yaw toward it (in place if needed) until the way ahead is open again.
            # "No return" = beyond the 4 m range = open.
            far = lambda d: d if ok(d) else 4.0
            dfe, dfl, dfr = far(df), far(r["dist_front_left"]), far(r["dist_front_right"])
            self.mode = "follow"
            dt = min(0.2, now - self.t_last) if self.t_last else 0.0
            # a turn, once started, goes on until the new corridor is straight ahead: both front
            # diagonals about equal and nothing close in front (or the walls agree on a small
            # heading error), capped at ~110 deg. Stopping when the front first opened left the
            # nose at ~50 deg, and the turn / follow back-and-forth ate the time at every corner.
            # (7) an obstacle ahead (a pillar): the front ray is short, but each front diagonal is
            # explained by its own side wall (about side x sqrt 2) or sees past the thing ahead.
            # (Test 1: "diagonals longer than front x sqrt 2" never held in a 2.4 m cave, so the
            # pillar was seen at 0.4 m and then taken for a corner.)
            # With one front ray a pillar and a wall across look the same from 1-2 m (the diagonals
            # hit the side walls either way), so Rob1 PEEKS like a pilot: stop, turn the nose 25 deg
            # right, then 25 deg left, then back. If the way ahead opens on a side, it is an
            # obstacle: side-step to that side and pass it. If not, it is a wall (the end).
            if (self.peek is None and not self.turn_dir and self.avoid_until <= now and ok(df)
                    and df < 1.7 and abs(dfl - dfr) <= 0.6 and not self.peeked):
                self.peek = {"step": 0, "turned": 0.0, "df0": df, "best": {1: 0.0, -1: 0.0}}
            if self.peek is not None:
                pk = self.peek
                plan = [(1, 0.45), (-1, 0.9), (1, 0.45)]          # (direction, angle rad)
                d_, ang = plan[pk["step"]]
                side = d_ if pk["step"] < 2 else 0
                if side and pk["turned"] > 0.15:   # look while turned to that side
                    pk["best"][side] = max(pk["best"][side], far(df))
                self.yaw_rate = 0.5 * d_
                pk["turned"] += 0.5 * dt
                vx, vy = 0.0, 0.0
                self.mode = "peek " + ("right" if d_ > 0 else "left")
                if pk["turned"] >= ang:
                    pk["step"] += 1
                    pk["turned"] = 0.0
                    if pk["step"] == len(plan):
                        self.peek, self.peeked = None, True
                        b = pk["best"]
                        open_side = max(b, key=b.get)
                        if b[open_side] > pk["df0"] + 0.7:            # opens on that side: obstacle
                            self.avoid_dir = open_side
                            self.avoid_until = now + 2.2
                        else:
                            self.wall_seen = True                       # a wall across
            elif self.peeked and dfe > 2.6:
                self.peeked = False                # past it: ready to peek at the next thing
            if self.peek is not None:
                pass
            elif self.avoid_until > now and not self.turn_dir:
                # side-step while the front still sees it, then ~0.45 m more (the front ray clears
                # the edge when the props still overlap it: tips are 0.39 m out), then fly past it
                # straight, without centring (centring pulls back into it)
                blocked = ok(df) and df < 2.6
                if blocked:
                    self.t_clear = None
                    self.avoid_until = max(self.avoid_until, now + 0.5)
                else:
                    self.t_clear = self.t_clear or now
                extra = (not blocked) and now - self.t_clear < 1.3
                if blocked or extra:
                    self.mode = "avoid " + ("right" if self.avoid_dir > 0 else "left")
                    vy = 0.35 * self.avoid_dir
                    vx = (0.12 if dfe > 0.9 else 0.0)
                    self.avoid_until = now + 4.5           # then 4.5 s straight past it
                else:
                    self.mode = "pass " + ("right" if self.avoid_dir > 0 else "left")
                    vy, vx = 0.0, min(vx, 0.5)
                self.yaw_rate = 0.0
            elif self.turn_dir:
                # "straight" from the diagonals only after some turning (mid-turn they can look
                # equal for a moment: a turn once stopped at -51 deg)
                straight = ((self.turn_done > 0.6 and dfe > 2.6 and abs(dfl - dfr) < 0.35)
                            or (self.turn_done > 0.3 and agree and abs(self.psi) < 0.08 and dfe > 2.0))
                if straight or self.turn_done > 1.9:
                    self.turn_dir, self.turn_done = 0, 0.0
            elif dfe < 2.5 and abs(dfl - dfr) > 0.6 and not wall_ahead:
                self.turn_dir, self.turn_done = (-1 if dfl > dfr else 1), 0.0      # + = right
            if self.turn_dir:
                self.mode = "turn " + ("right" if self.turn_dir > 0 else "left")
                # first go on to ~1 m from the wall ahead (about the middle of the new corridor)
                # with only a slow yaw, then turn there in place: turning while still 2 m out
                # swung the drone into the inner corner of the 90 deg turn into the low corridor
                if dfe > 1.15 and self.turn_done < 0.05:          # approach (not turning yet)
                    self.yaw_rate = 0.0
                    vx = min(vx, clip(0.5 * (dfe - 1.0), 0.08, 0.3))
                else:
                    self.yaw_rate = 0.6 * self.turn_dir
                    vx = 0.0 if dfe < 1.6 else min(vx, 0.2)
                self.turn_done += abs(self.yaw_rate) * dt + (1e-6 if self.yaw_rate else 0.0)
                vy *= 0.3          # side ranges in a corner see the opening: weak centring only
            elif self.avoid_until <= now:
                # (8) something sticking out of one wall ahead: drift away from that side early
                nl = ok(r["dist_front_left"]) and ok(dl) and r["dist_front_left"] < 0.7 * dl * math.sqrt(2)
                nr = ok(r["dist_front_right"]) and ok(dr) and r["dist_front_right"] < 0.7 * dr * math.sqrt(2)
                if nl != nr and dfe > 2.0:
                    self.mode = "dodge " + ("right" if nl else "left")
                    vy = clip(vy + (0.3 if nl else -0.3), -0.5, 0.5)
                    vx = min(vx, 0.5)
            if wall_ahead and (flown > self.min_dist or self.wall_seen) and self.peek is None:
                self.t_wall_ahead = self.t_wall_ahead or now
                if now - self.t_wall_ahead > 1.0:
                    self.phase = "land"
            else:
                self.t_wall_ahead = None
        if self.phase == "land":
            vx, vy, vz, self.yaw_rate = 0.0, 0.0, 0.0, 0.0
        self.t_last = now
        # what the pilot saw and decided (for debugging / logs)
        self.dbg = {"df": df, "dl": dl, "dr": dr, "dfl": r["dist_front_left"], "dfr": r["dist_front_right"],
                    "fl": fl, "ce": ce, "psi": self.psi, "e": e, "narrow": narrow, "mode": self.mode,
                    "vx": vx, "vy": vy, "vz": vz, "yaw": self.yaw_rate}
        return vx, vy, vz, self.phase, narrow
