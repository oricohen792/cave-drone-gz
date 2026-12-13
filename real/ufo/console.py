"""Local flight console: pick a flight program, fly it, watch the drone's camera live.  http://localhost:8765

    python console.py

One process owns the link to the drone (stick packets + video), so the live picture keeps running while a program
flies; every program runs inside this process with the same Drone and Video objects.

Programs:
  ref    ref_hover.py   one fixed reference picture from liftoff, sideways error on the yaw stick
  orb    rise10.py      picture locked in the air 2 s after takeoff, ORB, intermediate anchor frames
  <sha>  Yaron's wall_hover.py at that commit of origin/wall-hover-pd-trim (newest first, "Refresh" fetches)

Around Yaron's versions, without touching their logic: the commit's file is written to _yaron_<sha>.py and
imported from there, its git push is switched off (the console shares the flight after landing instead), and
the landing keeps the lean-back. STOP (or the space bar on the page) cuts the motors at once; LAND lands.
"""
import glob, importlib.util, json, os, shutil, subprocess, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

import rise10, ref_hover
import ufo_fly

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PORT, BRANCH = 8765, "origin/wall-hover-pd-trim"
SSID, HOME_SSID, IP = "WIFI-UFO-b08741", "Ori", "192.168.1.1"
FF = r"C:\Users\User\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe"

drone = video = None
S = dict(running=False, program="", started=0.0, log=[], result="", ssid="", commits=[], fetch_note="", shared="")


class WebKeys:
    """Stands in for msvcrt: the page's STOP / LAND buttons arrive here as key presses."""

    def __init__(self):
        self.q = []

    def kbhit(self):
        return bool(self.q)

    def getch(self):
        return self.q.pop(0) if self.q else b""


keys = WebKeys()


def log(msg):
    line = time.strftime("%H:%M:%S ") + str(msg)
    print(line)
    S["log"] = (S["log"] + [line])[-40:]
    try:
        with open(os.path.join(HERE, "console_last.txt"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def sh(cmd, cwd=None, timeout=60):
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, shell=isinstance(cmd, str))
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return 1, repr(e)


def wifi_now():
    out = sh("netsh wlan show interfaces")[1]
    for ln in out.splitlines():
        if " SSID" in ln and "BSSID" not in ln:
            return ln.split(":", 1)[1].strip()
    return ""


def refresh_commits(fetch=True):
    if fetch:
        code, out = sh(["git", "fetch", "-q", "origin"], cwd=REPO, timeout=25)
        S["fetch_note"] = "" if code == 0 else "לא הצלחתי למשוך מ-GitHub (אין אינטרנט?). מוצגים הקומיטים שכבר במחשב."
    code, out = sh(["git", "log", BRANCH, "-12", "--format=%h|%ad|%an|%s", "--date=format:%H:%M", "--", "real/ufo/wall_hover.py"], cwd=REPO)
    S["commits"] = [dict(zip(("sha", "time", "author", "subject"), ln.split("|", 3))) for ln in out.splitlines() if ln.count("|") >= 3] if code == 0 else []


def land_leanback(pitch_trim):
    """LAND for 1 s, then throttle down, lean-back kept all the way, then motors off (the drone link stays up)."""
    drone.press(ufo_fly.LAND, 1.0)
    t = time.time()
    while time.time() - t < 3.5:
        if keys.kbhit() and keys.getch() == b" ":
            break
        with drone.lock:
            drone.sticks.update(roll=128, yaw=128, pitch=128 + int(pitch_trim), thr=128 if time.time() - t < 1.0 else 0)
        time.sleep(0.05)
    drone.emergency(); time.sleep(1.6)


def load_yaron(sha):
    code, src = sh(["git", "show", f"{sha}:real/ufo/wall_hover.py"], cwd=REPO)
    if code != 0:
        raise RuntimeError("cannot read wall_hover.py at " + sha)
    path = os.path.join(HERE, f"_yaron_{sha}.py")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(f"_yaron_{sha}", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    for name in ("push_flight_artifacts_to_git", "push_reference_to_git"):        # never git-push in the air
        if hasattr(mod, name):
            setattr(mod, name, lambda out_dir: None)
    real_note = mod.note
    mod.note = lambda m: (real_note(m), S.__setitem__("log", (S["log"] + [time.strftime("%H:%M:%S ") + str(m)])[-40:]))[0]
    return mod


def share(out_dir):
    """Copy the flight to results/<day>/ (h264 so it plays in a browser) and push it. Needs the internet."""
    try:
        name = os.path.basename(out_dir); dst = os.path.join(HERE, "results", name[:8]); os.makedirs(dst, exist_ok=True)
        src = os.path.join(out_dir, "video.mp4")
        if os.path.exists(src) and os.path.getsize(src) > 20000:
            subprocess.run([FF, "-nostdin", "-loglevel", "error", "-y", "-i", src, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-vf", "scale=640:480:flags=neighbor", os.path.join(dst, name + ".mp4")], timeout=120)
        if os.path.exists(os.path.join(out_dir, "log.csv")):
            shutil.copy(os.path.join(out_dir, "log.csv"), os.path.join(dst, name + ".csv"))
        if os.path.exists(os.path.join(out_dir, "reference.jpg")):
            shutil.copy(os.path.join(out_dir, "reference.jpg"), os.path.join(dst, name + "-reference.jpg"))
        fr = os.path.join(out_dir, "frames")
        if os.path.isdir(fr):
            shutil.rmtree(os.path.join(dst, name + "-frames"), ignore_errors=True); shutil.copytree(fr, os.path.join(dst, name + "-frames"))
        sh(["git", "add", "real/ufo/results"], cwd=REPO)
        sh(["git", "commit", "-q", "-m", "Toy drone flight " + name], cwd=REPO)
        code, out = sh(["git", "push", "-q"], cwd=REPO, timeout=60)
        S["shared"] = f"הטיסה {name} עלתה למאגר" if code == 0 else f"הטיסה {name} נשמרה במחשב, ההעלאה למאגר נכשלה (אין אינטרנט?)"
    except Exception as e:
        S["shared"] = "שיתוף הטיסה נכשל: " + repr(e)
    log(S["shared"])


def run_flight(program, secs, trim):
    S.update(running=True, program=program, started=time.time(), result="", shared="")
    keys.q.clear()
    out_dir, reason = None, ""
    log(f"טיסה: {program}, {secs:.0f} שניות, נטייה {trim:+d}")
    try:
        if program == "ref":
            ref = cv2.imread(os.path.join(HERE, "reference_wall.png"))
            reason, out_dir = ref_hover.fly(drone, video, secs, ref_hover.Control(pitch_trim=trim), ref_hover.RefTracker(ref), keys)
        elif program == "orb":
            reason, out_dir = rise10.hover_flight(drone, video, secs, trim, keys)
        else:
            mod = load_yaron(program)
            ctrl = mod.WallHoverControl(pitch_bias=trim, trim=mod.load_trim())
            reason, out_dir = mod.run_loop(drone, video, secs, ctrl, os.path.join(HERE, "wall_flow_v3.py"), keys, fly=True)
            if reason != "stop":
                land_leanback(trim)                     # its own landing is neutral sticks: keep the lean-back
    except BaseException as e:                           # also SystemExit from a program's die()
        reason = "שגיאה בקוד: " + repr(e)
        log(traceback.format_exc()[-600:])
        try:
            land_leanback(trim)
        except Exception:
            drone.emergency()
    S.update(running=False, result=str(reason))
    log("הסתיים: " + str(reason))
    if out_dir and os.path.isdir(out_dir):
        threading.Thread(target=share, args=(out_dir,), daemon=True).start()


# make the programs' own notes show on the page
_rise_note = rise10.note
rise10.note = ref_hover.note = lambda m: (_rise_note(m), S.__setitem__("log", (S["log"] + [time.strftime("%H:%M:%S ") + str(m)])[-40:]))[0]

PAGE = """<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8"><title>רחפן - לוח טיסות</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 body{font-family:system-ui,Arial;margin:0;background:#14171c;color:#e8eaed}
 .wrap{max-width:1150px;margin:0 auto;padding:10px;display:grid;grid-template-columns:minmax(0,1fr);gap:12px}
 @media(min-width:980px){.wrap{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}}
 img{display:block;margin:0 auto;max-width:100%;max-height:56vh;border-radius:10px;background:#000}
 @media(min-width:980px){img{max-height:78vh;width:100%}}
 h2{font-size:15px;margin:10px 2px 6px;color:#aab}
 .prog{display:block;background:#1f242c;border:2px solid transparent;border-radius:10px;padding:9px 12px;margin-bottom:6px;cursor:pointer}
 .prog.sel{border-color:#2f6fed;background:#232c3d}
 .prog b{font-size:16px}.prog span{display:block;font-size:13px;color:#aab;margin-top:2px}
 .row{display:flex;gap:8px;margin:8px 0}.row>*{flex:1}
 button{font-size:19px;font-weight:700;padding:13px;border-radius:10px;border:0;color:#fff;cursor:pointer}
 button:disabled{background:#3a4150 !important;color:#8b93a3;cursor:default}
 #fly{background:#2fa84f}#stop{background:#e03e3e;font-size:23px}#land{background:#b7791f}
 .small{font-size:14px;padding:8px;background:#2b3340;font-weight:500}
 input{font-size:16px;padding:8px;border-radius:8px;border:1px solid #3a4150;background:#1f242c;color:#e8eaed;width:70px}
 label{font-size:14px;color:#cfd6e4}
 #status{font-size:16px;font-weight:600;padding:10px 12px;border-radius:10px;background:#1f242c;margin-bottom:6px}
 #log{font-family:Consolas,monospace;font-size:12px;background:#0f1216;border-radius:8px;padding:8px;height:170px;overflow:auto;direction:ltr;text-align:left;white-space:pre-wrap}
 .note{font-size:13px;color:#f0b429;margin:4px 2px}
</style></head><body>
<div class="wrap"><div>
<div id="status">מתחבר...</div>
<div class="row"><button id="stop" onclick="key('stop')">עצור מנועים (רווח)</button><button id="land" onclick="key('land')">נחיתה</button></div>
<h2>תוכנית טיסה</h2><div id="progs"></div><div class="note" id="fetch"></div>
<div class="row" style="align-items:center"><label>שניות <input id="secs" type="number" value="10" min="1" max="120"></label>
<label>נטייה אחורה <input id="trim" type="number" value="-30" min="-90" max="30"></label>
<button class="small" onclick="post('/refresh')">רענן קומיטים של ירון</button></div>
<div class="row"><button id="fly" onclick="fly()">המראה</button></div>
<div class="row"><button class="small" onclick="post('/wifi',{to:'drone'})">התחבר לרשת של הרחפן</button><button class="small" onclick="post('/wifi',{to:'home'})">חזור לרשת הבית</button></div>
</div><div><img src="/stream" alt="וידאו חי מהרחפן"><h2>יומן</h2><div id="log"></div></div></div>
<script>
const $=id=>document.getElementById(id); let sel='ref', lastLog='';
const post=(u,b)=>fetch(u,{method:'POST',body:JSON.stringify(b||{})});
const key=k=>post('/key',{k});
function fly(){ if(confirm('להמריא עם התוכנית שנבחרה?')) post('/fly',{program:sel,secs:+$('secs').value,trim:+$('trim').value}); }
document.addEventListener('keydown',e=>{ if(e.code==='Space'&&e.target.tagName!=='INPUT'){e.preventDefault();key('stop');} });
function progs(s){
 const base=[['ref','תמונת ייחוס קבועה + תיקון סיבוב','שלנו. נעילה על אותה תמונה מההמראה, הסטייה הצידה מתוקנת במקל הסיבוב.'],
             ['orb','נעילה באוויר (ORB)','שלנו. הטיסה שהחזיקה 5 שניות ב-15:14.']];
 const yar=s.commits.map(c=>[c.sha,'ירון '+c.sha+' ('+c.time+')',c.subject]);
 $('progs').innerHTML=base.concat(yar).map(p=>'<div class="prog'+(p[0]===sel?' sel':'')+'" onclick="sel=\\''+p[0]+'\\';tick1()"><b>'+p[1]+'</b><span>'+p[2]+'</span></div>').join('');
}
let last=null;
function tick1(){ if(last) progs(last); }
async function tick(){
 try{
  const s=await (await fetch('/state')).json(); last=s; progs(s);
  const ok=s.drone_age<2&&s.video_age<2;
  let t=s.running?('טס: '+s.program+' ('+Math.floor(s.elapsed)+' שניות)'):(!ok?('אין קשר לרחפן. רשת: '+(s.ssid||'לא מחובר')):'מוכן להמראה');
  if(!s.running&&s.result) t+=' | טיסה אחרונה: '+s.result;
  $('status').textContent=t; $('status').style.color=s.running?'#f0b429':(ok?'#3ccf5a':'#f25757');
  $('fly').disabled=s.running||!ok; $('fetch').textContent=s.fetch_note+(s.shared?(' '+s.shared):'');
  const l=s.log.join('\\n'); if(l!==lastLog){lastLog=l;$('log').textContent=l;$('log').scrollTop=1e9;}
 }catch(e){$('status').textContent='השרת לא עונה';}
 setTimeout(tick,300);
}
tick();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body=b"", ctype="application/json"):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/state":
            st = dict(S, elapsed=time.time() - S["started"] if S["running"] else 0,
                      drone_age=time.time() - drone.last_reply if drone.last_reply else 99,
                      video_age=time.time() - video_t[0] if video_t[0] else 99)
            self._send(200, json.dumps(st).encode())
        elif self.path == "/stream":
            self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
            prev = None
            try:
                while True:
                    fr = video.frame
                    if fr is not None and fr is not prev:
                        prev = fr
                        ok, buf = cv2.imencode(".jpg", cv2.resize(fr, (640, 480)), [cv2.IMWRITE_JPEG_QUALITY, 75])
                        if ok:
                            b = buf.tobytes()
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b + b"\r\n")
                    time.sleep(0.04)
            except (BrokenPipeError, ConnectionError, OSError):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError:
            d = {}
        if self.path == "/key":
            if d.get("k") == "stop":
                keys.q.append(b" ")
                if not S["running"]:
                    drone.emergency()                    # also works with no program running
                log("STOP נלחץ")
            else:
                keys.q.append(b"l"); log("נחיתה נלחצה")
        elif self.path == "/fly":
            ready = drone.last_reply and time.time() - drone.last_reply < 2 and video_t[0] and time.time() - video_t[0] < 2
            prog = str(d.get("program", ""))
            valid = prog in ("ref", "orb") or any(c["sha"] == prog for c in S["commits"])
            if S["running"] or not ready or not valid:
                self._send(409, b'{"ok":false}'); return
            secs = max(1.0, min(120.0, float(d.get("secs", 10)))); trim = int(max(-90, min(30, float(d.get("trim", -30)))))
            threading.Thread(target=run_flight, args=(prog, secs, trim), daemon=True).start()
        elif self.path == "/refresh":
            threading.Thread(target=refresh_commits, daemon=True).start()
        elif self.path == "/wifi":
            if not S["running"]:
                name = SSID if d.get("to") == "drone" else HOME_SSID
                threading.Thread(target=lambda: (sh(f'netsh wlan connect name="{name}"'), log("מתחבר לרשת " + name)), daemon=True).start()
        else:
            self.send_error(404); return
        self._send(200, b'{"ok":true}')


video_t, ssid_t = [0.0], [0.0]


def watch():
    prev = None
    while True:
        fr = video.frame
        if fr is not None and fr is not prev:
            prev, video_t[0] = fr, time.time()
        if time.time() - ssid_t[0] > 3:
            ssid_t[0] = time.time(); S["ssid"] = wifi_now()
        time.sleep(0.1)


if __name__ == "__main__":
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
    drone, video = ufo_fly.Drone(), ufo_fly.Video()
    threading.Thread(target=watch, daemon=True).start()
    threading.Thread(target=refresh_commits, daemon=True).start()
    print(f"flight console: http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
