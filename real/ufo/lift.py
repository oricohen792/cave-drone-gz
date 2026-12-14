"""Run option "lift": fly like lifting the drone by hand over the rug (14/12 14:05 and 14:10).

Takeoff with the drone's takeoff flag, LIFT_HOLD_S seconds with every channel at center (no correction at all, the
drone's own altitude hold), then land flag, throttle 0, motors off. Filmed; the black box adds up the picture motion
frame to frame (a single reference is lost within a fraction of a second when the drone moves fast) and records the
picture sharpness (blurry = on / near the floor). Its own file, so it has its own commit in the program table.
"""
import chancheck

LIFT_HOLD_S = 8.0
PLAN = [("climb", {}, chancheck.CLIMB_WAIT_S), ("hold", {}, LIFT_HOLD_S)]


def fly(drone, video, msvcrt):
    return chancheck.fly(drone, video, msvcrt, steps=PLAN, tag="lift")
