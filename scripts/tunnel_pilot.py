"""tunnel_pilot.py: the sensor-only tunnel-following control law (shared by autopilot.py and
the TAKE CONTROL button in keyboard_fly.py).

Inputs are only range readings (CaveAero topics, -1 / NaN = nothing in range):
    dist_front, dist_left, dist_right   horizontal ranges from the body centre (m)
    floor_dist, ceil_dist               rotor-to-floor / rotor-to-ceiling (m)
Output: body-frame velocity command for PX4 offboard (forward, right, down) and a phase.

    lateral : steer toward the middle, vy = -k * (left - right) / 2
    vertical: hold the rotors at min(mid-height, cruise) above the floor
    forward : cruise speed, slower where narrow, ramps down near something ahead,
              slower while off-centre
    finish  : something within `stop` m ahead after `min_dist` m flown -> "land"
"""
import math


def ok(v):
    return v is not None and v == v and v >= 0


def clip(v, lo, hi):
    return max(lo, min(hi, v))


class TunnelPilot:
    def __init__(self, vmax=1.0, vnarrow=0.35, cruise=0.6, stop=1.2, min_dist=20.0):
        self.vmax, self.vnarrow, self.cruise = vmax, vnarrow, cruise
        self.stop, self.min_dist = stop, min_dist
        self.phase = "climb"

    def reset(self):
        self.phase = "climb"

    def step(self, v, flown):
        """v: dict of sensor readings; flown: metres travelled since the start.
        Returns (vx_forward, vy_right, vz_down, phase, narrow)."""
        dl, dr, df = v.get("dist_left"), v.get("dist_right"), v.get("dist_front")
        fl, ce = v.get("floor_dist"), v.get("ceil_dist")
        width = dl + dr if ok(dl) and ok(dr) else float("nan")
        narrow = ok(width) and width < 1.4

        target_h = self.cruise
        if ok(fl) and ok(ce):
            target_h = min(self.cruise, (fl + ce) / 2)
        vz = -clip(1.5 * (target_h - fl), -0.4, 0.5) if ok(fl) else -0.3

        e = (dl - dr) / 2 if ok(dl) and ok(dr) else 0.0
        lim = 0.25 if narrow else 0.5
        vy = -clip(1.4 * e, -lim, lim)

        vx = 0.0
        if self.phase == "climb":
            if ok(fl) and fl > target_h - 0.08:
                self.phase = "cruise"
        elif self.phase == "cruise":
            vx = self.vnarrow if narrow else self.vmax
            if ok(df):
                vx = min(vx, max(0.0, 0.6 * (df - self.stop)))
            vx *= clip(1 - abs(e) / 0.35, 0.3, 1.0)
            if ok(df) and df < self.stop + 0.1 and flown > self.min_dist:
                self.phase = "land"
        if self.phase == "land":
            vx, vy, vz = 0.0, 0.0, 0.0
        return vx, vy, vz, self.phase, narrow
