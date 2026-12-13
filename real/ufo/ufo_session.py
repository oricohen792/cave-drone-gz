"""Run one drone script on the drone WiFi and ALWAYS return to the home WiFi:  python ufo_session.py SCRIPT.py [args]
The PC leaves the home WiFi only after you press Enter (the internet is off until the end)."""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SSID, HOME, IP = "WIFI-UFO-b08741", "Ori", "192.168.1.1"


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout + r.stderr


def on(s):
    return f": {s}" in sh("netsh wlan show interfaces")


input(f"Press Enter to switch the PC to the drone WiFi and run {sys.argv[1]} ...")
try:
    for _ in range(4):
        sh(f'netsh wlan connect name="{SSID}" ssid="{SSID}"')
        for _ in range(10):
            time.sleep(1)
            if on(SSID):
                break
        if on(SSID):
            break
    ok = any("TTL=" in sh(f"ping -n 1 -w 500 {IP}") or time.sleep(1) for _ in range(15))
    print("on drone WiFi:", on(SSID), "| drone answers:", ok)
    if ok:
        env = dict(os.environ, OPENCV_FFMPEG_LOGLEVEL="-8")
        subprocess.run([sys.executable, os.path.join(HERE, sys.argv[1]), *sys.argv[2:]], env=env, cwd=HERE)
finally:
    print("returning to", HOME)
    for _ in range(5):
        sh(f'netsh wlan connect name="{HOME}"')
        time.sleep(6)
        if on(HOME):
            print("back on", HOME)
            break
    print("DONE.")
