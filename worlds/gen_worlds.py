#!/usr/bin/env python3
"""Generate the SDF worlds in this folder.

All worlds carry the full list of PX4 systems: a world that lists its own <plugin>s
replaces PX4's server.config, so physics / IMU / baro / mag / navsat must be listed here.
The CaveAero plugin is in every world except open_air; tunnel_box_noaero has it with every
aerodynamic effect switched off (same sensors and prop-strike), as the A/B control.

    python3 worlds/gen_worlds.py      # rewrites worlds/*.sdf
"""
import random
import struct
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
FUEL = "https://fuel.gazebosim.org/1.0/OpenRobotics/models/"

SYSTEMS = """
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-air-pressure-system" name="gz::sim::systems::AirPressure"/>
    <plugin filename="gz-sim-air-speed-system" name="gz::sim::systems::AirSpeed"/>
    <plugin filename="gz-sim-apply-link-wrench-system" name="gz::sim::systems::ApplyLinkWrench"/>
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
    <plugin filename="gz-sim-magnetometer-system" name="gz::sim::systems::Magnetometer"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <!-- PX4's optical-flow system: turns the x500_flow downward camera into flow messages -->
    <plugin filename="libOpticalFlowSystem.so" name="custom::OpticalFlowSystem"/>"""

def cave_aero(effects=True):
    """CaveAero plugin block. effects=False keeps the sensors (rays), prop-strike and topics
    but switches off every aerodynamic force: the A/B control with identical sensing."""
    on = "true" if effects else "false"
    return f"""
    <!-- the drone's own near-surface aerodynamics (plugins/cave_aero){"" if effects else ": EFFECTS OFF (control)"} -->
    <plugin filename="CaveAero" name="cave_aero::CaveAero">
      <model_name>x500_0</model_name>
      <base_link>base_link</base_link>
      <rotor_count>4</rotor_count>
      <motor_constant>8.54858e-06</motor_constant>
      <rotor_velocity_slowdown>10</rotor_velocity_slowdown>  <!-- must match the motor model -->
      <rotor_radius>0.14</rotor_radius>
      <ray_range>4.0</ray_range>
      <rotor_ray_offset>0.10</rotor_ray_offset>
      <body_ray_offset>0.25</body_ray_offset>
      <prop_strike>true</prop_strike>
      <enable_ground>{on}</enable_ground>
      <enable_ceiling>{on}</enable_ceiling>
      <enable_wall>{on}</enable_wall>
      <enable_turbulence>{on}</enable_turbulence>
      <seed>1</seed>
      <!-- range-sensor noise on the published distances (ToF / small lidar class) -->
      <range_noise_std>0.015</range_noise_std>
      <range_noise_frac>0.01</range_noise_frac>
      <range_dropout>0.02</range_dropout>
      <range_outlier>0.005</range_outlier>
      <range_dust_dropout>0.3</range_dust_dropout>
    </plugin>"""

COMMON = """
    <gravity>0 0 -9.8</gravity>
    <!-- PX4's default world field + location (Zurich), the pair PX4 is tested with. Changing either
         one alone gave PX4 a heading error of 10-12 deg (its declination lookup vs the simulated
         magnetometer). The location has no effect on the tunnel physics. -->
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <scene>
      <grid>false</grid>
      <ambient>0.4 0.4 0.4 1</ambient>
      <background>0.1 0.1 0.12 1</background>
      <shadows>false</shadows>
    </scene>
    <light name="sun" type="directional">
      <pose>0 0 50 0 0 0</pose>
      <cast_shadows>false</cast_shadows>
      <direction>0.2 0.3 -0.9</direction>
      <diffuse>0.8 0.8 0.8 1</diffuse>
    </light>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>47.397971057728974</latitude_deg>
      <longitude_deg>8.546163739800146</longitude_deg>
      <elevation>488</elevation>
    </spherical_coordinates>"""

GROUND = """
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <pose>0 0 -5 0 0 0</pose>
          <geometry><box><size>2000 2000 10</size></box></geometry>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <material><diffuse>0.55 0.5 0.42 1</diffuse></material>
        </visual>
      </link>
    </model>"""


def world(name, body, aero=True, step=0.004, effects=True):
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!-- generated by worlds/gen_worlds.py: edit that file, not this one -->
<sdf version="1.9">
  <world name="{name}">
    <physics type="ode">
      <max_step_size>{step}</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>{int(round(1 / step))}</real_time_update_rate>
    </physics>
{SYSTEMS}{cave_aero(effects) if aero else ""}
{COMMON}
{GROUND}
{body}
  </world>
</sdf>
"""


def box(name, x0, x1, y0, y1, z0, z1, rgb="0.45 0.42 0.4"):
    """Static axis-aligned box from its min/max corners (m)."""
    cx, cy, cz = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
    sx, sy, sz = x1 - x0, y1 - y0, z1 - z0
    g = f"<geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>"
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="c">{g}</collision>
        <visual name="v">{g}<material><diffuse>{rgb} 1</diffuse></material></visual>
      </link>
    </model>"""


def tunnel_box():
    """A straight rectangular tunnel along +x with a narrow section.

    x  -3 .. 12 : 2.0 m wide, 2.2 m high   (ground effect / wall tests)
    x  12 .. 20 : 1.0 m wide, 1.2 m high   (ceiling + both walls: worst case)
    x  20 .. 30 : 2.0 m wide, 2.2 m high
    The drone spawns at the origin, on the floor, centred.
    Known geometry, so the plugin's ray distances can be checked against it.
    """
    t = 0.3  # wall thickness
    parts = []
    for i, (x0, x1, w, h) in enumerate([(-3, 12, 2.0, 2.2), (12, 20, 1.0, 1.2), (20, 30, 2.0, 2.2)]):
        parts.append(box(f"wall_left_{i}", x0, x1, w / 2, w / 2 + t, 0, h + t))
        parts.append(box(f"wall_right_{i}", x0, x1, -w / 2 - t, -w / 2, 0, h + t))
        parts.append(box(f"ceiling_{i}", x0, x1, -w / 2 - t, w / 2 + t, h, h + t, "0.35 0.33 0.32"))
    # step faces where the section changes (block the gaps above / beside the narrow part)
    for i, xs in enumerate([12, 20]):
        parts.append(box(f"step_top_{i}", xs - 0.15, xs + 0.15, -1.3, 1.3, 1.2, 2.5))
        parts.append(box(f"step_l_{i}", xs - 0.15, xs + 0.15, 0.5, 1.3, 0, 1.2))
        parts.append(box(f"step_r_{i}", xs - 0.15, xs + 0.15, -1.3, -0.5, 0, 1.2))
    parts.append(box("end_back", -3.3, -3.0, -1.3, 1.3, 0, 2.5))
    parts.append(box("end_front", 30.0, 30.3, -1.3, 1.3, 0, 2.5))
    parts.append(floor_tiles(-3, 31, -1, 1))
    return "".join(parts)


def rock_texture(path, n=512, seed=7):
    """Grey speckled 'rock' PNG (pure python): optical flow needs texture to track; a flat
    colour gives it nothing, like a real flow sensor over a featureless floor."""
    rnd = random.Random(seed)
    img = [[0.5] * n for _ in range(n)]
    for _ in range(1800):                            # blobs of different sizes and shades
        cx, cy, r = rnd.randrange(n), rnd.randrange(n), rnd.choice([2, 3, 4, 6, 9, 14])
        shade = rnd.choice([0.05, 0.2, 0.8, 0.95])     # dark or light rock, sharp-edged
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    row = img[(cy + dy) % n]                # wraps: the texture tiles seamlessly
                    row[(cx + dx) % n] = shade
    raw = b"".join(bytes([0]) + bytes(
        max(0, min(255, int(v * 255 + rnd.uniform(-12, 12)))) for v in row) for row in img)
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = (bytes([137, 80, 78, 71, 13, 10, 26, 10]) + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(png)


def floor_tiles(x0, x1, y0, y1, size=2.0):
    """Visual-only textured floor (1 mm above the ground) in size x size tiles: one texture
    per tile keeps ~4 mm per pixel, enough detail for the flow camera at 0.2..2 m."""
    vis = []
    x = x0
    while x < x1 - 1e-6:
        y = y0
        while y < y1 - 1e-6:
            vis.append(f"""
        <visual name="t_{len(vis)}">
          <pose>{x + size / 2:.3f} {y + size / 2:.3f} 0.001 0 0 0</pose>
          <geometry><plane><normal>0 0 1</normal><size>{size} {size}</size></plane></geometry>
          <material>
            <diffuse>1 1 1 1</diffuse>
            <pbr><metal><albedo_map>textures/rock.png</albedo_map></metal></pbr>
          </material>
        </visual>""")
            y += size
        x += size
    return f"""
    <model name="floor_texture">
      <static>true</static>
      <link name="link">{"".join(vis)}
      </link>
    </model>"""


def fuel(name, model, x, y, z=0.0, yaw=0.0):
    return f"""
    <include>
      <name>{name}</name>
      <uri>{FUEL}{model}</uri>
      <pose>{x} {y} {z} 0 0 {yaw}</pose>
    </include>"""


def subt_cave():
    """DARPA SubT cave tiles from Gazebo Fuel (downloaded on first run, then cached).

    Tiles are 25 m squares (as laid out in the SubT simple_cave worlds).
    """
    return "".join([
        fuel("tile_start", "Cave Starting Area", 0, 0),
        fuel("tile_1", "Cave Straight 01", 25, 0),
        fuel("tile_2", "Cave Straight 02", 50, 0),
        fuel("tile_3", "Cave Corner 01", 75, 0),
    ])


def main():
    rock_texture(HERE / "textures" / "rock.png")
    out = {
        "tunnel_box": world("tunnel_box", tunnel_box()),
        "subt_cave": world("subt_cave", subt_cave()),
        "tunnel_box_noaero": world("tunnel_box_noaero", tunnel_box(), effects=False),  # A/B control
        "open_air": world("open_air", "", aero=False),
    }
    for name, sdf in out.items():
        (HERE / f"{name}.sdf").write_text(sdf, encoding="utf-8", newline="\n")
        print("wrote", HERE / f"{name}.sdf")


if __name__ == "__main__":
    main()
