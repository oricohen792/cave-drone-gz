#!/usr/bin/env python3
"""keyboard_fly.py: fly the simulated drone with the keyboard, see it from above and from the side.

Run while launch_headless.sh is up (any world):
    python3 scripts/keyboard_fly.py            # world name read from logs/latest
    python3 scripts/keyboard_fly.py --world tunnel_box

The keys act like the two sticks of an RC transmitter (MAVLink MANUAL_CONTROL to PX4),
so PX4 flies exactly as with a real radio; the physics (Gazebo + CaveAero) is unchanged.
Keys are on/off, so each axis ramps up/down smoothly to feel more like a stick.

    W/S  forward/back (pitch)      A/D  left/right (roll)
    <-/-> yaw                      Up/Down  climb/descend (throttle)
    Shift  gentle (half)           Space  arm + take off
    L  land     K  kill motors     1/2/3  Position / Altitude / Stabilized
    R  reset to start (after a crash)       Esc  quit

The view is drawn from Gazebo's true pose. Walls are read from the world SDF (static boxes),
so tunnel_box and any generated world are drawn; Fuel meshes (subt_cave) only show the rays.
Score: time from x=0 to the far end, wall touches (wall_dist < prop tip), closest wall, crash.
A prop that touches anything breaks (CaveAero): no thrust on that motor, the drone falls = crash.
"""
import argparse
import math
import os
import re
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pygame
from pymavlink import mavutil

REPO = Path(__file__).resolve().parent.parent

try:
    from gz.transport13 import Node
    from gz.msgs10.double_pb2 import Double
    from gz.msgs10.pose_v_pb2 import Pose_V
except ImportError:
    Node = None

MODEL = "x500_0"
PROP_TIP = 0.42           # m from body centre to the prop tip (x500): closer = touching
AERO = ["floor_dist", "ceil_dist", "wall_dist", "ground_ratio", "ceiling_ratio",
        "wall_force", "turb_force", "dust", "thrust", "props_broken"]
# PX4 custom main modes
MODES = {"POSITION": 3, "ALTITUDE": 2, "STABILIZED": 7}


# ------------------------------------------------------------------ world geometry
def load_boxes(sdf_path):
    """Static axis-aligned boxes (x0,x1,y0,y1,z0,z1) from a world SDF."""
    boxes = []
    try:
        root = ET.parse(sdf_path).getroot()
    except Exception:
        return boxes
    for m in root.iter("model"):
        if m.get("name") == "ground_plane":
            continue
        pose = [float(v) for v in (m.findtext("pose") or "0 0 0 0 0 0").split()]
        size = m.find(".//collision/geometry/box/size")
        if size is None:
            continue
        sx, sy, sz = (float(v) for v in size.text.split())
        x, y, z = pose[:3]
        boxes.append((x - sx / 2, x + sx / 2, y - sy / 2, y + sy / 2, z - sz / 2, z + sz / 2))
    return boxes


# ------------------------------------------------------------------ state from gz + MAVLink
class Sim:
    def __init__(self, world, url):
        self.world = world
        self.pose = None            # (x, y, z, yaw) true, gz world frame
        self.aero = {k: float("nan") for k in AERO}
        self.armed = False
        self.mode = "?"
        self.alt = float("nan")
        self.status = []            # recent STATUSTEXT
        if Node:
            self.node = Node()
            self.node.subscribe(Pose_V, f"/world/{world}/dynamic_pose/info", self._pose)
            for k in AERO:
                self.node.subscribe(Double, f"/cave_aero/{k}", self._aero(k))
        self.m = mavutil.mavlink_connection(url, source_system=255, source_component=190)
        threading.Thread(target=self._rx, daemon=True).start()

    def _pose(self, msg):
        for p in msg.pose:
            if p.name == MODEL:
                q = p.orientation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                self.pose = (p.position.x, p.position.y, p.position.z, yaw)

    def _aero(self, k):
        def f(msg):
            self.aero[k] = msg.data
        return f

    def _rx(self):
        while True:
            msg = self.m.recv_match(blocking=True, timeout=1)
            if msg is None:
                continue
            t = msg.get_type()
            if t == "HEARTBEAT" and msg.get_srcComponent() == 1 and msg.type != mavutil.mavlink.MAV_TYPE_GCS:
                self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                main = (msg.custom_mode >> 16) & 0xFF
                sub = (msg.custom_mode >> 24) & 0xFF
                names = {1: "MANUAL", 2: "ALTITUDE", 3: "POSITION", 5: "ACRO", 6: "OFFBOARD", 7: "STABILIZED"}
                if main == 4:
                    self.mode = {2: "TAKEOFF", 3: "LOITER", 6: "LAND"}.get(sub, f"AUTO.{sub}")
                else:
                    self.mode = names.get(main, str(main))
            elif t == "STATUSTEXT":
                self.status = (self.status + [msg.text])[-4:]
            elif t == "LOCAL_POSITION_NED":
                self.alt = -msg.z

    # commands
    def cmd(self, command, *p):
        p = list(p) + [0] * (7 - len(p))
        self.m.mav.command_long_send(self.m.target_system or 1, 1, command, 0, *p)

    def set_mode(self, main, sub=0):
        self.cmd(mavutil.mavlink.MAV_CMD_DO_SET_MODE,
                 mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, main, sub)

    def arm(self, on, force=False):
        self.cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1 if on else 0, 21196 if force else 0)

    def takeoff(self):
        self.set_mode(MODES["POSITION"])
        self.arm(True)
        self.set_mode(4, 2)   # AUTO.TAKEOFF to MIS_TAKEOFF_ALT

    def manual(self, x, y, z, r):
        """sticks: x pitch fwd, y roll right, r yaw right in -1..1; z throttle 0..1."""
        c = lambda v: int(max(-1000, min(1000, v * 1000)))
        self.m.mav.manual_control_send(self.m.target_system or 1, c(x), c(y), int(max(0, min(1000, z * 1000))), c(r), 0)

    def heartbeat(self):
        self.m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)

    def reset(self, spawn):
        """Teleport the model back to the start (Gazebo set_pose service)."""
        subprocess.run(["gz", "topic", "-t", "/cave_aero/repair", "-m", "gz.msgs.Empty", "-p", ""],
                       capture_output=True)   # fix broken props
        x, y, z = spawn
        req = f'name: "{MODEL}", position: {{x: {x}, y: {y}, z: {z}}}, orientation: {{w: 1}}'
        subprocess.run(["gz", "service", "-s", f"/world/{self.world}/set_pose", "--reqtype", "gz.msgs.Pose",
                        "--reptype", "gz.msgs.Boolean", "--timeout", "2000", "--req", req],
                       capture_output=True)


# ------------------------------------------------------------------ score
class Score:
    def __init__(self, x_start=0.5, x_end=29.0):
        self.x_start, self.x_end = x_start, x_end
        self.reset()

    def reset(self):
        self.t0 = None
        self.t_end = None
        self.touches = 0
        self.touching = False
        self.min_wall = float("inf")
        self.crashed = False
        self.best = getattr(self, "best", None)

    def update(self, sim):
        if not sim.pose:
            return
        x, y, z, _ = sim.pose
        now = time.time()
        if self.t0 is None and x > self.x_start and sim.armed:
            self.t0 = now
        if self.t0 and self.t_end is None and sim.aero["props_broken"] > 0:
            self.crashed = True      # prop strike = crash, like in reality
            self.t_end = now
        if self.t0 and self.t_end is None:
            w = sim.aero["wall_dist"]
            if w >= 0:
                self.min_wall = min(self.min_wall, w)
                t = w < PROP_TIP
                if t and not self.touching:
                    self.touches += 1
                self.touching = t
            if x >= self.x_end:
                self.t_end = now
                if not self.crashed and (self.best is None or self.t_end - self.t0 < self.best):
                    self.best = self.t_end - self.t0
            # crash: disarmed (or flipped) away from the start while timing
            if not sim.armed and z > 0.0 and x > self.x_start + 0.5:
                self.crashed = True
                self.t_end = now

    def text(self):
        if self.t0 is None:
            return "fly past x=0.5 m to start the clock"
        t = (self.t_end or time.time()) - self.t0
        s = f"time {t:5.1f}s  touches {self.touches}  closest wall {self.min_wall:.2f} m"
        if self.crashed:
            s += "  CRASHED"
        elif self.t_end:
            s += "  FINISHED"
        if self.best:
            s += f"  best {self.best:.1f}s"
        return s


# ------------------------------------------------------------------ main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default=None)
    ap.add_argument("--url", default="udpin:127.0.0.1:14540")
    ap.add_argument("--spawn", default=os.environ.get("SPAWN", "0,0,0.25"))
    args = ap.parse_args()

    world = args.world
    if world is None:
        latest = os.path.realpath(REPO / "logs" / "latest")
        mm = re.search(r"-(\w+)$", latest)
        world = mm.group(1) if mm else "tunnel_box"
    boxes = load_boxes(REPO / "worlds" / f"{world}.sdf")
    spawn = tuple(float(v) for v in args.spawn.split(","))

    sim = Sim(world, args.url)
    score = Score()

    pygame.init()
    W, H = 1200, 700
    scr = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f"cave drone: {world}  (keyboard)")
    font = pygame.font.SysFont("dejavusansmono", 15)
    big = pygame.font.SysFont("dejavusansmono", 20, bold=True)
    clock = pygame.time.Clock()

    # world -> screen: top view (upper) and side view (lower), x along the tunnel
    xs = [b[0] for b in boxes] + [b[1] for b in boxes] or [-3, 30]
    x_min, x_max = min(xs) - 1, max(xs) + 1
    scale = (W - 40) / (x_max - x_min)
    TOP_Y, SIDE_Y = 200, 520             # screen y of world y=0 (top) and z=0 (side)
    sx = lambda x: 20 + (x - x_min) * scale
    sy_top = lambda y: TOP_Y - y * scale
    sy_side = lambda z: SIDE_Y - z * scale

    stick = {"x": 0.0, "y": 0.0, "z": 0.5, "r": 0.0}
    trail = []
    last_hb = 0
    running = True
    while running:
        dt = clock.tick(50) / 1000.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if k == pygame.K_ESCAPE:
                    running = False
                elif k == pygame.K_SPACE:
                    sim.takeoff()
                    score.reset()
                elif k == pygame.K_l:
                    sim.set_mode(4, 6)
                elif k == pygame.K_k:
                    sim.arm(False, force=True)
                elif k == pygame.K_1:
                    sim.set_mode(MODES["POSITION"])
                elif k == pygame.K_2:
                    sim.set_mode(MODES["ALTITUDE"])
                elif k == pygame.K_3:
                    sim.set_mode(MODES["STABILIZED"])
                elif k == pygame.K_r:
                    sim.arm(False, force=True)
                    time.sleep(0.2)
                    sim.reset(spawn)
                    score.reset()
                    trail.clear()

        keys = pygame.key.get_pressed()
        gain = 0.5 if (keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]) else 1.0
        target = {
            "x": gain * (keys[pygame.K_w] - keys[pygame.K_s]),
            "y": gain * (keys[pygame.K_d] - keys[pygame.K_a]),
            "r": gain * (keys[pygame.K_RIGHT] - keys[pygame.K_LEFT]),
            "z": 0.5 + 0.5 * gain * (keys[pygame.K_UP] - keys[pygame.K_DOWN]),
        }
        # ramp toward the target like a stick being moved (full travel in ~0.3 s)
        for a in stick:
            d = target[a] - stick[a]
            step = 3.5 * dt
            stick[a] += max(-step, min(step, d))
        # in Stabilized there is no altitude hold: centre throttle ~ hover (PX4 MPC_THR_HOVER)
        sim.manual(stick["x"], stick["y"], stick["z"], stick["r"])
        if time.time() - last_hb > 1:
            sim.heartbeat()
            last_hb = time.time()
        score.update(sim)

        # ---------------------------------------------------------- draw
        scr.fill((18, 18, 22))
        pygame.draw.line(scr, (60, 60, 70), (0, 360), (W, 360))
        scr.blit(font.render("TOP VIEW  (x along the tunnel, y left)", True, (150, 150, 160)), (20, 8))
        scr.blit(font.render("SIDE VIEW (x along the tunnel, z up)", True, (150, 150, 160)), (20, 368))
        for (x0, x1, y0, y1, z0, z1) in boxes:
            # top view: boxes that reach into the flying height band
            if z0 < 2.5:
                pygame.draw.rect(scr, (90, 84, 78), pygame.Rect(sx(x0), sy_top(y1), (x1 - x0) * scale, (y1 - y0) * scale))
            # side view: the ceiling / anything spanning the tunnel centre line
            if y0 <= 0 <= y1:
                pygame.draw.rect(scr, (90, 84, 78), pygame.Rect(sx(x0), sy_side(z1), (x1 - x0) * scale, (z1 - z0) * scale))
        pygame.draw.line(scr, (120, 108, 90), (sx(x_min), sy_side(0)), (sx(x_max), sy_side(0)), 3)

        if sim.pose:
            x, y, z, yaw = sim.pose
            trail.append((x, y, z))
            trail = trail[-1500:]
            if len(trail) > 1:
                pygame.draw.lines(scr, (60, 110, 160), False, [(sx(a), sy_top(b)) for a, b, _ in trail], 1)
                pygame.draw.lines(scr, (60, 110, 160), False, [(sx(a), sy_side(c)) for a, _, c in trail], 1)
            # drone: prop-tip circle + heading
            col = (240, 80, 70) if score.touching else (250, 210, 80)
            r = max(3, int(PROP_TIP * scale))
            pygame.draw.circle(scr, col, (int(sx(x)), int(sy_top(y))), r, 2)
            pygame.draw.line(scr, col, (sx(x), sy_top(y)),
                             (sx(x + PROP_TIP * 1.5 * math.cos(yaw)), sy_top(y + PROP_TIP * 1.5 * math.sin(yaw))), 2)
            pygame.draw.rect(scr, col, pygame.Rect(sx(x) - r, sy_side(z) - 3, 2 * r, 6), 2)
            # dust cloud under the drone (side view)
            dust = sim.aero["dust"]
            if dust > 0.02:
                s = pygame.Surface((int(6 * r), int(3 * r)), pygame.SRCALPHA)
                pygame.draw.ellipse(s, (200, 180, 140, int(160 * min(1, dust))), s.get_rect())
                scr.blit(s, (sx(x) - 3 * r, sy_side(0) - 2 * r))

        # ---------------------------------------------------------- HUD
        a = sim.aero
        f = lambda v, n=2: "  -  " if (v is None or (isinstance(v, float) and math.isnan(v)) or v < 0) else f"{v:.{n}f}"
        hud = [
            f"{'ARMED' if sim.armed else 'disarmed':8s}  mode {sim.mode:10s}  "
            + (f"x {sim.pose[0]:6.2f}  y {sim.pose[1]:5.2f}  z {sim.pose[2]:4.2f} m" if sim.pose else "no pose yet"),
            f"floor {f(a['floor_dist'])}  ceiling {f(a['ceil_dist'])}  wall {f(a['wall_dist'])} m   "
            f"thrust {f(a['thrust'], 1)} N"
            + (f"   PROPS BROKEN: {int(a['props_broken'])}  (R = repair + reset)" if a["props_broken"] > 0 else ""),
            f"ground x{f(a['ground_ratio'], 3)}  ceiling x{f(a['ceiling_ratio'], 3)}  "
            f"wall pull {f(a['wall_force'])} N  turbulence {f(a['turb_force'])} N  dust {f(a['dust'])}",
        ]
        y0 = 600
        for line in hud:
            scr.blit(font.render(line, True, (220, 220, 220)), (20, y0))
            y0 += 20
        scr.blit(big.render(score.text(), True, (120, 220, 140)), (20, 330))
        help_ = "W/S fwd  A/D side  <-/-> yaw  Up/Dn climb  Shift gentle | Space takeoff  L land  K kill  1/2/3 mode  R reset"
        scr.blit(font.render(help_, True, (130, 130, 140)), (20, 676))
        for i, s in enumerate(sim.status[-3:]):
            scr.blit(font.render(s[:70], True, (230, 170, 90)), (W - 560, 8 + 18 * i))
        # stick indicators
        for i, (lx, ly, label) in enumerate([(stick["r"], 1 - 2 * stick["z"], "L"), (stick["y"], -stick["x"], "R")]):
            cx, cy = W - 150 + i * 80, 610
            pygame.draw.rect(scr, (70, 70, 80), pygame.Rect(cx - 30, cy - 30, 60, 60), 1)
            pygame.draw.circle(scr, (250, 210, 80), (int(cx + lx * 28), int(cy + ly * 28)), 5)
        pygame.display.flip()

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
