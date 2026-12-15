"""Does the WIFI-UFO drone have a second (belly) camera? Motors stay off.

Run after the console's "connect to drone" button (PC on WIFI-UFO, console streaming on :8765).
Takes a frame from the console's /stream, sends the camera-switch command 06 02 (Juliii-p/e88-drone-pc-control
PROTOCOL.md section 3) to UDP 192.168.1.1:7099, takes another frame,
then switches back with 06 01. Saves cam_before.jpg, cam_second.jpg, cam_back.jpg next to this file.
If cam_second shows the floor while the drone sits flat, the round lens on the belly is a camera.

Result 2026-12-15 18:10, drone flat on the floor: 06 01 = BELLY camera (dark, lens on the floor), 06 02 = FRONT
camera (wall, door, floor line). So the round lens under the drone is a second camera, and the drone remembers
the last choice.
"""
import os, socket, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DRONE = ("192.168.1.1", 7099)


def grab(name):
    """One JPEG from the console's multipart /stream."""
    with urllib.request.urlopen("http://localhost:8765/stream", timeout=5) as r:
        buf = b""
        t0 = time.time()
        while time.time() - t0 < 5:
            buf += r.read(4096)
            a = buf.find(b"\xff\xd8")
            b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
            if a >= 0 and b > 0:
                jpg = buf[a:b + 2]
                open(os.path.join(HERE, name), "wb").write(jpg)
                print(f"{name}: {len(jpg)} bytes")
                return jpg
    print(f"{name}: no frame (is the console connected to the drone?)")
    return None


def send(cmd):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for _ in range(5):
        s.sendto(cmd, DRONE)
        time.sleep(0.1)
    s.close()


if __name__ == "__main__":
    before = grab("cam_before.jpg")
    if before is None:
        sys.exit(1)
    send(bytes([0x06, 0x02]))
    time.sleep(2.5)
    second = grab("cam_second.jpg")
    send(bytes([0x06, 0x01]))
    time.sleep(2.5)
    grab("cam_back.jpg")
    if second is not None:
        print("same picture" if second == before else "picture changed: compare cam_before.jpg / cam_second.jpg")
