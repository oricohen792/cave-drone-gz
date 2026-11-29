# Real toy drone: WIFI-UFO (E88/E99 family)

Ori's toy drone (HST remote with a screen, case "X11-16(2.4G)") is an E88/E99 "WIFI-UFO" drone.
Its protocol is in github Juliii-p/e88-drone-pc-control PROTOCOL.md.

- **Network.** Open WiFi `WIFI-UFO-b08741`. The drone is at `192.168.1.1`, and the PC gets `192.168.1.100`.
- **Video.** `rtsp://192.168.1.1:7070/webcam`, MJPEG 240x320. It streams only while UDP 7099 sees traffic.
- **Control.** UDP `192.168.1.1:7099`.
  - The stick packet is `03 66 roll pitch thr yaw flags xor 99`, sent every 50 ms.
  - A heartbeat `01 01` goes every 1 s. `08 01` means control off: video stays alive and the motors stay off.
  - Flags: `01` takeoff, `02` land, `04` emergency stop.
  - The drone replies `53 01 00 00 00`. That is its module id only; it sends no telemetry.
- **Internet while flying.** The PC has one WiFi card. The iPhone on a USB cable gives the internet: install the Apple Devices app and turn on the Personal Hotspot. The WiFi then stays on the drone.

| Script | What it does |
|---|---|
| `ufo_join.py` | Joins the drone WiFi only if the internet keeps working, otherwise goes back to "Ori" |
| `ufo_fly.py` | Keyboard flight with live video. Black box in `flights/<time>/` (`video.mp4` and `log.csv`) |
| `ufo_live.py` | Live video window only, motors off |
| `ufo_hop.py` | One scripted hop: takeoff, land, motors off. It leaves and rejoins the home WiFi by itself |
| `ufo_probe.py`, `ufo_video.py` | The first probes. They leave and rejoin the home WiFi by themselves |
