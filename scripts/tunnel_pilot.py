"""tunnel_pilot.py: the sensor-only tunnel-following control law (used by the TAKE CONTROL button
in keyboard_fly.py; autopilot.py has an older inline copy).

Inputs are only range readings (CaveAero topics, -1 / NaN = no return):
    dist_front, dist_left, dist_right             horizontal ranges from the body centre (m)
    dist_front_left/back_left/back_right/front_right   the 45 deg diagonals
    floor_dist, ceil_dist                         rotor-to-floor / rotor-to-ceiling (m)
The sensors are noisy (gaussian, dropouts, spurious short readings), so every reading goes
through a short median filter that also bridges brief dropouts.

Output: body-frame velocity command for PX4 offboard (forward, right, down), a yaw rate
(self.yaw_rate, rad/s, + = turn right) and a phase.

    heading : align the nose with the walls. For a straight wall, the two diagonals on one side
              give the heading error psi: tan(psi) = (back - front) / (back + front)
              (psi > 0 = nose turned toward that wall). Without GPS the heading drifts and wall
              turbulence turns the drone; a nose turned 12 deg made the front ray hit the side
              wall in the 1 m section and looked like the end of the tunnel.
    lateral : steer toward the middle, vy = -k * (left - right) / 2
    vertical: hold the rotors at min(mid-height, cruise) above the floor
    forward : cruise speed, slower where narrow, ramps down near something ahead,
              slower while off-centre or turned
    finish  : a wall ahead (front AND both front diagonals short) for 1 s while aligned,
              after `min_dist` m flown -> "land"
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


class TunnelPilot:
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
            if dfe < 2.5 and abs(dfl - dfr) > 0.6 and not wall_ahead:
                self.mode = "turn " + ("left" if dfl > dfr else "right")
                k = clip((2.5 - dfe) / 1.2, 0.35, 1.0)
                self.yaw_rate = (-0.7 if dfl > dfr else 0.7) * k     # + = right
                vx = min(vx, 0.25)
            # an obstacle (a pillar): close ahead but both diagonals long (not a wall across the
            # tunnel) -> side-step toward the side with more room, creep forward
            elif ok(df) and df < 2.2 and dfl > df * math.sqrt(2) + 0.4 and dfr > df * math.sqrt(2) + 0.4:
                right = far(dr) > far(dl)
                self.mode = "avoid " + ("right" if right else "left")
                vy = 0.35 if right else -0.35
                vx = min(vx, 0.12)
                self.yaw_rate = 0.0
            if wall_ahead and flown > self.min_dist:
                self.t_wall_ahead = self.t_wall_ahead or now
                if now - self.t_wall_ahead > 1.0:
                    self.phase = "land"
            else:
                self.t_wall_ahead = None
        if self.phase == "land":
            vx, vy, vz, self.yaw_rate = 0.0, 0.0, 0.0, 0.0
        return vx, vy, vz, self.phase, narrow
