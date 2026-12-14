"""Run option "hop": up for a second and down.

Takeoff with the drone's takeoff flag (it climbs by itself, ~2.8-4.5 s after the flag), then HOP_HOLD_S seconds in the
air with every channel at center, then land flag, throttle 0, motors off. Filmed, with the picture motion added up
frame to frame and the sharpness in the black box (same recording as "lift"). Its own file = its own commit.
"""
import chancheck

HOP_HOLD_S = 1.0
PLAN = [("climb", {}, chancheck.CLIMB_WAIT_S), ("hold", {}, HOP_HOLD_S)]


def fly(drone, video, msvcrt):
    return chancheck.fly(drone, video, msvcrt, steps=PLAN, tag="lift")
