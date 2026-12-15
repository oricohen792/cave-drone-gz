"""Local flight console: a wrapper around flight logics.  http://localhost:8765     python console.py

The console owns the link to the drone (stick packets + video) and only wraps the logic: pick a run option in the
combo, fly it, watch the live video with the choices of this run and the black-box values as they are written,
and on landing the run is packed into the flight log at the bottom (version, result, video, CSV, reference).

Run options (the combo):
  ref    ref_hover.py  one fixed reference picture from liftoff, sideways error on the yaw stick   (ours)
  orb    rise10.py     picture locked in the air 2 s after takeoff, ORB + anchor frames           (ours)
  <sha>  wall_hover.py at that commit of origin/wall-hover-pd-trim (Yaron), newest first

Around a commit's logic, without touching it: its file is written to _yaron_<sha>.py and imported from there, its
git push is switched off (the console shares the run after landing), every black-box row is flushed so the page
can show it live, and the landing keeps the lean-back. STOP (or the space bar on the page) cuts the motors.
The flight log is flights/console_runs.json; a copy goes to results/<day>/runs.json in the repo.
"""
import importlib.util, json, os, shutil, subprocess, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

import rise10, ref_hover
import ufo_fly

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PORT, BRANCH = 8765, "origin/wall-hover-pd-trim"
SHOW_COMMITS = 300                                  # every version of Yaron's is a row in the program table
SSID, HOME_SSID = "WIFI-UFO-b08741", "Ori"
RUNS = os.path.join(HERE, "flights", "console_runs.json")
FF = r"C:\Users\User\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe"
OURS = {"ref": "שלנו: ייחוס קבוע (של אורי) + תיקון סיבוב | המראה של הרחפן",

        "orb": "שלנו: נעילה באוויר, ORB (rise10)",
        "dir": "בדיקת כיוון לכל ערוץ: המראה, ואז פולס קטן לכל צד ב-roll, pitch, yaw, thr",
        "lift": "כמו ההרמה ביד: המראה, 8 שניות במקום בלי שום תיקון (כל הערוצים באמצע), נחיתה. מודד תזוזה מתמונה לתמונה",
        "manual": "ערכים קבועים מהדף: ARM, ואז thr / roll / pitch / yaw קבועים כל הטיסה, ואז נחיתה רכה (רק הגז יורד בהדרגה). בלי ניתוח תמונה",
        "hop": "קפיצה: ARM, גז קבוע +40 שנייה אחת למעלה עם roll -15 ו-pitch -15 נגד הסחיפה, גז 0, כיבוי. בלי ניתוח תמונה"}
REF_FILES = {"ref": "reference_wall.png", "refy": "reference_yaron.png", "refa": "reference_wall.png", "refya": "reference_yaron.png"}
REF_TAKEOFF = {"refa": "arm", "refya": "arm"}

drone = video = None
S = dict(cam=None, upload=None, last=None, loading=False, running=False, pre=False, arming=False, connecting="", current=None, tele={}, log=[], ssid="", commits=[], fetch_note="", note="", internet=False, pending_calibration=None)
video_t, ssid_t = [0.0], [0.0]


class WebKeys:
    """Stands in for msvcrt: the page's STOP / LAND buttons arrive here as key presses."""

    def __init__(self):
        self.q = []

    def kbhit(self):
        return bool(self.q)

    def getch(self):
        return self.q.pop(0) if self.q else b""


keys = WebKeys()
fly_lock = threading.Lock()


class _FlushWriter:
    def __init__(self, w, f):
        self.w, self.f = w, f

    def writerow(self, row):
        self.w.writerow(row); self.f.flush()


class FlushCsv:
    """csv, with a writer that flushes each row: the black box on disk is then never behind the flight."""
    import csv as _csv

    def __getattr__(self, name):
        return getattr(self._csv, name)

    def writer(self, f, *a, **k):
        return _FlushWriter(self._csv.writer(f, *a, **k), f)


rise10.csv = ref_hover.csv = FlushCsv()


def log(msg):
    line = time.strftime("%H:%M:%S ") + str(msg)
    print(line)
    S["log"] = (S["log"] + [line])[-60:]
    try:                                                   # kept on disk: who pressed what, and when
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
    for ln in sh("netsh wlan show interfaces")[1].splitlines():
        if " SSID" in ln and "BSSID" not in ln:
            return ln.split(":", 1)[1].strip()
    return ""


def switch_wifi(name):
    """Windows refuses a profile it has not seen in its last scan ("not available to connect"), and it barely
    scans while connected. So: disconnect first (that starts a scan), then retry the connect for half a minute."""
    log("מחליף לרשת " + name + "...")
    S["connecting"] = "מתחבר לרחפן... (זה לוקח עד חצי דקה)"
    try:
        sh("netsh wlan disconnect")
        for attempt in range(8):
            time.sleep(3 if attempt == 0 else 4)
            S["connecting"] = f"מתחבר לרחפן... ניסיון {attempt + 1} מתוך 8 (זה לוקח עד חצי דקה)"
            code, out = sh(f'netsh wlan connect name="{name}" ssid="{name}"')
            for _ in range(6):
                if wifi_now() == name:
                    S["ssid"] = name; log("מחובר לרשת " + name)
                    S["connecting"] = "מחובר לרשת הרחפן, מחכה לתשובה ולווידאו..."
                    for _ in range(20):                      # until the drone answers and the video starts
                        if drone.last_reply and time.time() - drone.last_reply < 2 and video_t[0] and time.time() - video_t[0] < 2:
                            break
                        time.sleep(0.5)
                    return True
                time.sleep(1)
        log("לא הצלחתי להתחבר לרשת " + name + ": " + out.strip()[:120])
        return False
    finally:
        S["connecting"] = ""


ORI_SITE = "http://127.0.0.1:8766"     # Ori's own hover site (C:\\dev\\ori-hover): only one program may talk to the drone


def free_ori_site():
    """Ori's site holds the drone link? Ask it to let go (it refuses mid-flight). Returns '' or a reason not to go on."""
    import urllib.request
    try:
        st = json.loads(urllib.request.urlopen(ORI_SITE + "/state", timeout=2).read() or b"{}")
    except Exception:
        return ""                                        # not running: nothing to free
    if st.get("running"):
        return "האתר של אורי (8766) באמצע טיסה: לא מנתקים אותו עכשיו"
    try:
        req = urllib.request.Request(ORI_SITE + "/disconnect", data=b"{}", headers={"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=5).read() or b"{}")
    except Exception as e:
        return "לא הצלחתי לנתק את האתר של אורי (8766): " + repr(e)[:80]
    if not r.get("ok"):
        return "האתר של אורי (8766) לא הסכים להתנתק: " + (r.get("msg") or "")
    log("האתר של אורי (8766) נותק מהרחפן כדי שרק האתר הזה ידבר איתו")
    time.sleep(0.5)                                       # its last packets out of the way
    return ""


def connect_drone():
    """The connect button (Ori 15/12): free Ori's site if it holds the drone, get the PC onto the drone's WiFi, then open
    a FRESH link (new UDP socket + new video reader: a link kept from before a WiFi drop or a battery swap can look
    alive and still not reach the motors, 08:33/08:35 15/12), and wait for the drone's answer and the video."""
    global drone, video
    S["connecting"] = "מתחבר לרחפן..."
    try:
        why = free_ori_site()
        if why:
            log(why); S["note"] = why
            return
        if wifi_now() != SSID and not switch_wifi(SSID):
            return
        S["connecting"] = "פותח קשר חדש לרחפן..."
        old_d, old_v = drone, video
        drone, video = ufo_fly.Drone(), ufo_fly.Video()
        for o in (old_d, old_v):
            try:
                o.stop.set()
                if o is old_d:
                    o.sock.close()
            except Exception:
                pass
        video_t[0] = 0
        for _ in range(40):
            if drone.last_reply and time.time() - drone.last_reply < 2 and video_t[0] and time.time() - video_t[0] < 2:
                log("מחובר לרחפן: יש תשובה ויש וידאו"); S["note"] = ""
                return
            time.sleep(0.5)
        log("נפתח קשר חדש, אבל " + ("אין תשובה מהרחפן" if not (drone.last_reply and time.time() - drone.last_reply < 2) else "אין וידאו") + " אחרי 20 שניות")
    finally:
        S["connecting"] = ""


def refresh_commits(fetch=True):
    if fetch:
        code, _ = sh(["git", "fetch", "-q", "origin"], cwd=REPO, timeout=25)
        S["fetch_note"] = "" if code == 0 else "לא הצלחתי למשוך מ-GitHub (אין אינטרנט?). מוצגים הקומיטים שכבר במחשב."
    # only the newest few of Yaron's versions in the combo (older commits stay in git and in the flight log)
    # every branch of Yaron's (origin/wall-hover-*), newest first: he opens new branches for new ideas
    code, out = sh(["git", "log", "--remotes=origin/wall-hover*", "-" + str(SHOW_COMMITS), "--format=%h|%ad|%ct|%s", "--date=format:%d/%m %H:%M", "--", "real/ufo/"], cwd=REPO)
    S["commits"] = [dict(zip(("sha", "time", "epoch", "subject"), ln.split("|", 3))) for ln in out.splitlines() if ln.count("|") >= 3] if code == 0 else []
    refresh_ours()


def auto_refresh():
    """New versions of Yaron's (and ours) show up by themselves: fetch every minute, never during a flight."""
    while True:
        time.sleep(60)
        if not S["running"]:
            try:
                refresh_commits()
            except Exception:
                pass


OUR_FILES = {"ref": "ref_hover.py", "refy": "ref_hover.py", "refa": "ref_hover.py", "refya": "ref_hover.py", "orb": "rise10.py", "dir": "chancheck.py", "lift": "lift.py", "hop": "hop.py", "manual": "manual.py"}
our_sha, our_time = {}, {}


def refresh_ours():
    """The commit each of our own run options is at: the last commit on this checkout that touched its file
    (with a + when the file on disk has changes that are not committed yet)."""
    for prog, fname in OUR_FILES.items():
        code, out = sh(["git", "log", "-1", "--format=%h|%ad|%ct", "--date=format:%d/%m %H:%M", "--", "real/ufo/" + fname], cwd=REPO)
        sha, when, epoch = (out.strip().split("|") + ["?", "", "0"])[:3] if out.strip() else ("?", "", "0")
        dirty = sh(["git", "status", "--porcelain", "--", "real/ufo/" + fname], cwd=REPO)[1].strip() != ""
        our_sha[prog] = sha + ("+" if dirty else "")
        our_time[prog] = (when, int(epoch) if epoch.isdigit() else 0)


YARON_ONLY = True      # Ori 2026-12-14: this site is Yaron's only; Ori's own logic moved to its own repo / site (ori-hover)


def options():
    """One row per commit, commit number first, newest first (Yaron's; ours only when YARON_ONLY is off)."""
    rows = [] if YARON_ONLY else [(our_time.get(k, ("", 0))[1], k, f"{our_sha.get(k, '?')} | {our_time.get(k, ('', 0))[0]} | {v}") for k, v in OURS.items()]
    rows += [(int(c.get("epoch") or 0), c["sha"], f"{c['sha']} | {c['time']} | ירון | {c['subject']}") for c in S["commits"]]
    rows.sort(key=lambda r: -r[0])
    return [[k, label] for _, k, label in rows]


def programs():
    """The program table: one row per version, newest first (ours and Yaron's together)."""
    # one program = one file = its own commit (Ori: every commit has one program only); a shared commit is flagged
    shas = [our_sha.get(k) for k in OURS]
    rows = [] if YARON_ONLY else [dict(key=k, sha=our_sha.get(k, "?") + (" ⚠ אותו קומיט כמו תוכנית אחרת" if shas.count(our_sha.get(k)) > 1 else ""),
                 time=our_time.get(k, ("", 0))[0], epoch=our_time.get(k, ("", 0))[1],
                 who="שלנו", desc=v.replace("שלנו: ", "")) for k, v in OURS.items()]
    rows += [dict(key=c["sha"], sha=c["sha"], time=c["time"], epoch=int(c.get("epoch") or 0), who="ירון", desc=c["subject"])
             for c in S["commits"]]
    rows.sort(key=lambda r: -r["epoch"])
    return rows


def label_of(program):
    return next((text for key, text in options() if key == program), program)


# ---- flowchart of each run option, read from its source code only (flowcode.py: nothing is run) ----
import flowlogic
flow_cache, flow_err = {}, {}


def flow_key(program):
    commit = our_sha.get(program) if program in OURS else program
    return f"{program}-{commit}"


def flow_doc(program):
    """The flowchart of this option at its current version (ours: the file on disk, Yaron: that commit)."""
    if program not in [o[0] for o in options()]:
        return None
    k = flow_key(program)
    if k not in flow_cache or program in OURS:              # ours may change on disk: read again (it is fast)
        try:
            doc = dict(program=program, logic=flowlogic.build(program), source="logic",
                       label=label_of(program), commit=our_sha.get(program, program))
            flow_cache[k] = doc; flow_err.pop(program, None)
        except Exception as e:
            flow_err[program] = repr(e)[:300]
            return None
    return flow_cache[k]


def load_runs():
    try:
        return json.load(open(RUNS, encoding="utf-8"))
    except (OSError, ValueError):
        return []


def save_runs(runs):
    os.makedirs(os.path.dirname(RUNS), exist_ok=True)
    json.dump(runs, open(RUNS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def land_like_code():
    """What wall_hover's main() does after run_loop (ufo_fly.Drone.land_and_stop): LAND 1 s, neutral sticks with
    throttle 0 for 2.5 s, motors off. Only difference: the drone link is not closed, the console keeps it."""
    drone.press(ufo_fly.LAND, 1.0)
    t = time.time()
    while time.time() - t < 3.5:
        if keys.kbhit():                                 # STOP or LAND pressed while it lands: motors off now
            keys.getch(); log("נלחץ בזמן הנחיתה: מנועים כבויים מיד")   # (Ori 15/12 09:23: "עצור" did not stop it)
            break
        if time.time() - t >= 1.0:
            with drone.lock:
                drone.sticks.update(roll=128, pitch=128, yaw=128, thr=0)
        time.sleep(0.05)
    drone.emergency(); time.sleep(1.6)


def code_default(src, flag, fallback):
    """The default a commit's own main() gives a command-line option, read from its source."""
    import re
    m = re.search(r'arg\(\s*"' + re.escape(flag) + r'"\s*,\s*(-?[0-9.]+)', src)
    return float(m.group(1)) if m else fallback


CONSOLE_MODULES = {"console", "ufo_fly", "rise10", "ref_hover", "wall_flow_v3", "vision_hold", "flowcode", "flowlogic",
                   "replaydata", "flowvideo", "chancheck", "lift", "hop", "manual"}


def load_commit(sha):
    """-> (module, source). Imported from the commit's own file, unchanged."""
    code, src = sh(["git", "show", f"{sha}:real/ufo/wall_hover.py"], cwd=REPO)
    if code != 0:
        raise RuntimeError("cannot read wall_hover.py at " + sha)
    # his commit can bring its own helper modules (7f94b990: wall_hover_vision.py): take every .py of real/ufo at
    # that commit into _yaron/<sha>/ and import from there; modules the console already uses stay the console's
    import sys
    folder = os.path.join(HERE, "_yaron", sha)
    os.makedirs(folder, exist_ok=True)
    done = os.path.join(folder, ".complete")             # a commit never changes: its files are copied once
    code, names = (0, "") if os.path.isfile(done) else sh(["git", "ls-tree", "--name-only", sha, "real/ufo/"], cwd=REPO)
    for rel in [n.strip() for n in names.splitlines() if n.strip().endswith(".py")]:
        base = os.path.basename(rel)
        if base == "console.py":
            continue
        c2, body = sh(["git", "show", f"{sha}:{rel}"], cwd=REPO)
        if c2 == 0:
            with open(os.path.join(folder, base), "w", encoding="utf-8", newline="\n") as f:
                f.write(body)
    if names:
        open(done, "w").close()
    sys.path[:] = [x for x in sys.path if os.path.join(HERE, "_yaron") not in x]
    sys.path.insert(0, folder)
    for base in os.listdir(folder):                     # drop helper modules of an earlier commit
        name = base[:-3]
        if base.endswith(".py") and name in sys.modules and name not in CONSOLE_MODULES:
            del sys.modules[name]
    path = os.path.join(folder, "wall_hover.py")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(f"_yaron_{sha}", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    # helpers his code imports only inside a function (693c638a: takeoff_calibration in run_loop) are imported now,
    # so their folder can be fixed below before they write anything
    import ast as _ast
    local = {n[:-3] for n in os.listdir(folder) if n.endswith(".py")} - CONSOLE_MODULES - {"wall_hover"}
    todo, seen = [src], set()
    while todo:
        try:
            tree = _ast.parse(todo.pop())
        except SyntaxError:
            continue
        for node in _ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, _ast.Import) else \
                    [node.module] if isinstance(node, _ast.ImportFrom) and node.module and not node.level else []
            for nm in names:
                nm = nm.split(".")[0]
                if nm in local and nm not in seen and not nm.startswith("test"):
                    seen.add(nm)
                    try:
                        importlib.import_module(nm)
                        todo.append(open(os.path.join(folder, nm + ".py"), encoding="utf-8").read())
                    except Exception as e:
                        log(f"{nm} לא נטען מראש: {e!r}"[:160])
    # his code runs from _yaron/<sha>/ but must use the real folder: flights, results and trim.json (Yaron's file)
    from pathlib import PurePath
    for m in [mod] + [sys.modules[n[:-3]] for n in os.listdir(folder) if n.endswith(".py") and n[:-3] in sys.modules
                      and n[:-3] not in CONSOLE_MODULES and getattr(sys.modules[n[:-3]], "__file__", "").startswith(folder)]:
        for k, v in list(vars(m).items()):              # HERE, DEFAULT_STORE, ... that point into _yaron/<sha>
            if isinstance(v, (str, PurePath)) and not k.startswith("__") and os.path.normcase(str(v)).startswith(os.path.normcase(folder)):
                fixed = HERE + str(v)[len(folder):]
                setattr(m, k, type(v)(fixed) if isinstance(v, PurePath) else fixed)
        if hasattr(m, "HERE"):
            m.HERE = type(m.HERE)(HERE) if isinstance(m.HERE, PurePath) else HERE
        if hasattr(m, "TRIM_PATH"):
            old, m.TRIM_PATH = m.TRIM_PATH, os.path.join(HERE, "trim.json")
            for fn in vars(m).values():                  # defaults like load_trim(path=TRIM_PATH) were bound at import
                d = getattr(fn, "__defaults__", None)
                if callable(fn) and d and old in d:
                    fn.__defaults__ = tuple(m.TRIM_PATH if x == old else x for x in d)
    for name in ("push_flight_artifacts_to_git", "push_reference_to_git"):        # never git-push in the air
        if hasattr(mod, name):
            setattr(mod, name, lambda out_dir: None)
    mod.csv = FlushCsv()
    real_note = mod.note
    mod.note = lambda m: (real_note(m), log(m))[0]
    return mod, src


def newest_flight_dir(since):
    best = None
    for name in os.listdir(os.path.join(HERE, "flights")):
        p = os.path.join(HERE, "flights", name)
        if os.path.isdir(p) and os.path.getmtime(p) >= since - 1 and (best is None or name > os.path.basename(best)):
            best = p
    return best


def telemetry():
    """While a run flies: the last black-box row of its folder, plus the sticks that are going out right now."""
    while True:
        cur = S["current"]
        if S["running"] and cur:
            d = cur.get("dir") or newest_flight_dir(cur["started"])
            if d:
                cur["dir"] = d
                try:
                    with open(os.path.join(d, "log.csv"), encoding="utf-8", errors="replace") as f:
                        lines = [ln for ln in f.read().splitlines() if ln.strip()]
                    if len(lines) >= 2:
                        S["tele"] = dict(zip(lines[0].replace(",", " ").split(), lines[-1].split(",")))
                except OSError:
                    pass
            st = dict(drone.sticks)
            S["tele"] = dict(S["tele"], out_roll=st.get("roll", 128) - 128, out_pitch=st.get("pitch", 128) - 128,
                             out_yaw=st.get("yaw", 128) - 128, out_thr=st.get("thr", 128) - 128)
        time.sleep(0.15)


def normalize_out(out_dir):
    """A run that wrote results-style files (<name>.csv, <name>-frames/, <name>-reference.jpg; Yaron's takeoffcal) gets
    the usual video.mp4 / log.csv / reference.jpg / frames next to them, so it is packed and replayed like every run."""
    import glob as _g
    name = os.path.basename(out_dir.rstrip("/\\"))
    if not os.path.exists(os.path.join(out_dir, "log.csv")) and os.path.exists(os.path.join(out_dir, name + ".csv")):
        shutil.copy(os.path.join(out_dir, name + ".csv"), os.path.join(out_dir, "log.csv"))
    if not os.path.exists(os.path.join(out_dir, "reference.jpg")) and os.path.exists(os.path.join(out_dir, name + "-reference.jpg")):
        shutil.copy(os.path.join(out_dir, name + "-reference.jpg"), os.path.join(out_dir, "reference.jpg"))
    fr = os.path.join(out_dir, name + "-frames")
    if not os.path.isdir(os.path.join(out_dir, "frames")) and os.path.isdir(fr):
        shutil.copytree(fr, os.path.join(out_dir, "frames"))
    files = sorted(_g.glob(os.path.join(out_dir, "frames", "*.jpg")))
    if files and not os.path.exists(os.path.join(out_dir, "video.mp4")):
        import cv2
        vw = cv2.VideoWriter(os.path.join(out_dir, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
        ts = [float(os.path.basename(f).split("_t")[1][:-4]) for f in files]
        k = 0
        for i in range(int(ts[-1] * 20) + 1):                # real time: each frame held until the next one
            while k + 1 < len(files) and ts[k + 1] <= i / 20:
                k += 1
            im = cv2.imread(files[k])
            if im is not None:
                vw.write(cv2.resize(im, (320, 240)))
        vw.release()
def _pending_calibration_from_dir(out_dir, reason, entry):
    """Build UI payload for operator physical labeling after a calibration flight."""
    if not out_dir or not os.path.isdir(out_dir):
        return None
    meta = {}
    calj = os.path.join(out_dir, "calibration.json")
    if os.path.isfile(calj):
        try:
            meta = json.load(open(calj, encoding="utf-8"))
        except Exception:
            meta = {}
    # Only treat as calibration if calibration.json exists or name ends with takeoffcal.
    name = os.path.basename(out_dir)
    if not meta and not name.endswith("-takeoffcal"):
        return None
    return {
        "flight_id": meta.get("flight_id") or name,
        "trial_id": meta.get("trial_id"),
        "throttle_offset": meta.get("requested_throttle_offset"),
        "tx_verified": meta.get("tx_verified"),
        "termination_reason": meta.get("termination_reason") or reason,
        "n_valid_moving_frames": meta.get("n_valid_moving_frames"),
        "vision_quality": meta.get("vision_quality"),
        "physical_outcome": meta.get("physical_outcome") or "UNKNOWN",
        "eligibility": meta.get("eligibility"),
        "exclusion_reason": meta.get("exclusion_reason"),
        "commit": (entry or {}).get("commit"),
        "out_dir": out_dir,
        "calibration_path": calj if os.path.isfile(calj) else None,
    }


def calibration_public_state():
    """Advisory takeoff-calibration status for the Hebrew operator UI."""
    try:
        from takeoff_calibration import TakeoffCalibration, PhysicalOutcome, resolve_calibration_store
        store = resolve_calibration_store(HERE)
        cal = TakeoffCalibration(path=store, workspace=HERE)
        rec = cal.recommendation()
        unlabeled = []
        for t in reversed(cal.trials):
            if (t.operator_physical_outcome or "UNKNOWN") == "UNKNOWN" and (t.physical_outcome or "UNKNOWN") == "UNKNOWN":
                unlabeled.append({
                    "trial_id": t.trial_id,
                    "flight_id": t.flight_id,
                    "throttle_offset": t.throttle_offset,
                    "trial_outcome": t.trial_outcome,
                    "eligibility": t.eligibility,
                    "exclusion_reason": t.exclusion_reason,
                    "tx_verified": t.tx_verified,
                })
            if len(unlabeled) >= 5:
                break
        recent = []
        for t in cal.trials[-12:]:
            recent.append({
                "trial_id": t.trial_id,
                "flight_id": t.flight_id,
                "throttle_offset": t.throttle_offset,
                "trial_outcome": t.trial_outcome,
                "physical_outcome": t.physical_outcome,
                "operator_physical_outcome": t.operator_physical_outcome,
                "vision_quality": t.vision_quality,
                "eligibility": t.eligibility,
                "exclusion_reason": t.exclusion_reason,
                "tx_verified": t.tx_verified,
                "controllable_takeoff": t.controllable_takeoff,
                "thrust_sufficient": t.thrust_sufficient,
            })
        return {
            "ok": True,
            "advisory_only": True,
            "auto_apply": False,
            "store": str(store),
            "session": {
                "session_id": cal.session.session_id,
                "battery_or_session_id": cal.session.battery_or_session_id,
                "thr_min": cal.session.thr_min,
                "thr_max": cal.session.thr_max,
            },
            "recommendation": rec,
            "recent_trials": recent,
            "unlabeled": unlabeled,
            "n_trials": len(cal.trials),
            "n_eligible": (rec.get("uncertainty") or {}).get("n_eligible"),
            "pending": S.get("pending_calibration"),
        }
    except Exception as e:
        return {"ok": False, "error": str(e), "advisory_only": True, "auto_apply": False, "pending": S.get("pending_calibration")}

def pack(entry, out_dir):
    """After landing: copy the run to results/<day>/ (h264 so it plays in a browser), add it to the flight log, push."""
    try:
        normalize_out(out_dir)
        name = os.path.basename(out_dir); day = name[:8]
        dst = os.path.join(HERE, "results", day); os.makedirs(dst, exist_ok=True)
        src = os.path.join(out_dir, "video.mp4")
        if os.path.exists(src) and os.path.getsize(src) > 20000:
            subprocess.run([FF, "-nostdin", "-loglevel", "error", "-y", "-i", src, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-vf", "scale=640:480:flags=neighbor", os.path.join(dst, name + ".mp4")], timeout=120)
            entry["video"] = f"{day}/{name}.mp4"
        if os.path.exists(os.path.join(out_dir, "log.csv")):
            shutil.copy(os.path.join(out_dir, "log.csv"), os.path.join(dst, name + ".csv")); entry["csv"] = f"{day}/{name}.csv"
        if os.path.exists(os.path.join(out_dir, "reference.jpg")):
            shutil.copy(os.path.join(out_dir, "reference.jpg"), os.path.join(dst, name + "-reference.jpg"))
            entry["reference"] = f"{day}/{name}-reference.jpg"
        try:                                             # the program's own log lines and reference pictures, for the replay
            import replaydata
            replaydata.add(entry, out_dir, dst, name, time.mktime(time.strptime(entry["when"], "%Y-%m-%d %H:%M:%S")) + 1.0, time.time())
        except Exception as e:
            log("נתוני ההקלטה נכשלו: " + repr(e)[:120])
        try:                                             # the video with Yaron's analysis (arrows to the reference)
            import flowvideo
            if flowvideo.make(out_dir, os.path.join(dst, name + "-refnow.mp4")):
                entry["flow_video"] = f"{day}/{name}-refnow.mp4"
        except Exception as e:
            log("וידאו הניתוח נכשל: " + repr(e)[:120])
        fr = os.path.join(out_dir, "frames")
        if os.path.isdir(fr):
            shutil.rmtree(os.path.join(dst, name + "-frames"), ignore_errors=True); shutil.copytree(fr, os.path.join(dst, name + "-frames"))
        if os.path.exists(os.path.join(out_dir, "drone_reply.csv")):  # the drone's reply packets (battery hunt)
            shutil.copy(os.path.join(out_dir, "drone_reply.csv"), os.path.join(dst, name + "-reply.csv"))
            entry["reply_csv"] = f"{day}/{name}-reply.csv"
        calj = os.path.join(out_dir, "calibration.json")
        if os.path.isfile(calj):
            shutil.copy(calj, os.path.join(dst, name + "-calibration.json"))
            entry["calibration"] = f"{day}/{name}-calibration.json"
        runs = load_runs(); runs.append(entry); save_runs(runs)
        json.dump(runs, open(os.path.join(dst, "runs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        sh(["git", "add", "real/ufo/results"], cwd=REPO)
        sh(["git", "commit", "-q", "-m", f"Toy drone flight {name} ({entry['program']})"], cwd=REPO)
        code, _ = sh(["git", "push", "-q"], cwd=REPO, timeout=60)
        note = f"הטיסה {name} נארזה ליומן" + (" ועלתה למאגר" if code == 0 else ", ההעלאה למאגר נכשלה (אין אינטרנט?)")
        if S["running"]:                                 # a newer run already flies: keep its page clean
            log(note); return
        S["note"] = note
    except Exception as e:
        S["note"] = "אריזת הטיסה נכשלה: " + repr(e)
    log(S["note"])


CAM = dict(fps=0.0, gap_ms=0.0, viewers=0)     # the camera's real frame rate on this PC (Ori 15/12: 41 vs 82 ms runs)


def cam_watch():
    """Counts every new picture the video reader gets (checked every 5 ms): frames per second over the last second
    and the median gap. Independent of the flight code, the page and the server preview."""
    prev, stamps = None, []
    while True:
        fr = video.frame if video is not None else None
        now = time.time()
        if fr is not None and fr is not prev:
            prev = fr; stamps.append(now)
        stamps = [t for t in stamps if now - t <= 1.0]
        gaps = sorted(b - a for a, b in zip(stamps, stamps[1:]))
        CAM["fps"] = float(len(stamps)); CAM["gap_ms"] = round(gaps[len(gaps) // 2] * 1000) if gaps else 0
        S["cam"] = dict(CAM)
        time.sleep(0.005)


class ReplyRec:
    """The drone's own reply packets during a run (Ori 15/12: look for a battery reading in them): every 50 ms the
    reply bytes, how old they are, the ping and the packet we sent. Written next to the flight as drone_reply.csv."""
    def __init__(self):
        self.rows, self.stop, self.t0 = [], threading.Event(), time.time()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.stop.is_set():
            d = drone
            self.rows.append((round(time.time() - self.t0, 2), d.reply or "",
                              round(time.time() - d.last_reply, 2) if d.last_reply else "", d.ping_ms if d.ping_ms is not None else "",
                              d.sent.hex(" ") if d.sent else "", CAM["fps"], CAM["gap_ms"], CAM["viewers"]))
            time.sleep(0.05)

    def save(self, out_dir):
        self.stop.set()
        if not out_dir or not os.path.isdir(out_dir):
            return
        import csv as _csv
        with open(os.path.join(out_dir, "drone_reply.csv"), "w", newline="", encoding="utf-8") as f:
            w = _csv.writer(f); w.writerow(["t", "reply", "reply_age_s", "ping_ms", "sent", "cam_fps", "cam_gap_ms", "video_viewers"]); w.writerows(self.rows)

    def cam_summary(self):
        f = [r[5] for r in self.rows if r[5]]
        if not f:
            return None
        return dict(fps=round(sum(f) / len(f), 1), fps_min=min(f), slow_pct=round(100 * sum(x < 15 for x in f) / len(f)),
                    viewers=max(r[7] for r in self.rows))


def use_commit_video(sha):
    """A commit that brings its own video reader (ufo_fly.Video with take_if_newer: numbered frames, decode time,
    overwritten-frame count; Yaron 7a14c761) gets it for the run: the console's reader is replaced by his before the
    flight (Ori 15/12 13:50). His reader still sets .frame, so the preview, recording and cam_watch keep working."""
    global video
    path = os.path.join(HERE, "_yaron", sha, "ufo_fly.py")
    if not os.path.isfile(path):
        return
    name = f"_yaron_ufo_fly_{sha}"
    if getattr(type(video), "__module__", "") == name:
        return                                           # already his reader of this commit
    try:
        import sys
        m = sys.modules.get(name)
        if m is None:
            spec = importlib.util.spec_from_file_location(name, path)
            m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
        if not hasattr(getattr(m, "Video", None), "take_if_newer"):
            return
        old = video                                      # the drone's stream: one reader at a time
        try:
            old.stop.set()
        except Exception:
            pass
        time.sleep(0.3)
        video = m.Video()
        t = time.time()
        while video.frame is None and time.time() - t < 5:
            time.sleep(0.05)
        log(f"קורא הווידאו של {sha} בשימוש (take_if_newer): " + ("יש תמונה" if video.frame is not None else "עוד אין תמונה אחרי 5 שניות"))
    except Exception as e:
        log("קורא הווידאו של הקומיט לא נטען, נשאר הקודם: " + repr(e)[:150])


def run_flight_safe(program, params=None):
    """run_flight, but a failure before the flight starts never leaves the console stuck as 'running'."""
    try:
        run_flight(program, params)
    except Exception:
        log("ההרצה נכשלה לפני ההמראה: " + traceback.format_exc()[-300:])
    finally:
        S["running"] = False                             # run_flight returns only when the flight is over
        S["loading"] = False


def run_flight(program, params=None):
    """Film, run, pack. Everything the flight does (time in the air, pitch, lock, landing) is the chosen code's
    own: the options its main() gets when it is run with no arguments."""
    # the page shows the NEW run from the press on (Ori 15/12 12:15: it kept counting the previous run while loading)
    S.update(pre=True, loading=True, tele={}, note="", log=[], last=None,
             current=dict(commit=program, label=label_of(program), when=time.strftime("%Y-%m-%d %H:%M:%S"), started=time.time(), dir=None))
    log("טוען את הגרסה " + program + "...")
    t_load = time.time()
    if not YARON_ONLY:
        refresh_ours()
    mod = src = None
    if program in REF_FILES:
        secs, trim = 20.0, -30                                  # ref_hover main(): --fly 20, --pitch-trim -30
    elif program == "orb":
        secs, trim = rise10.HOVER_DEFAULT_S, 0                  # rise10 main(): --hover, --pitch-trim 0
    elif program in ("dir", "lift", "hop", "manual"):
        secs, trim = 0, 0                                       # chancheck: fixed plan
    else:
        mod, src = load_commit(program)
        use_commit_video(program)
        secs, trim = code_default(src, "--fly", 10.0), int(code_default(src, "--pitch-trim", 0.0))
    entry = dict(id="", when=time.strftime("%Y-%m-%d %H:%M:%S"), program=program, commit=our_sha.get(program, program),
                 label=label_of(program), secs=secs, trim=trim,
                 result="", held="")
    S["loading"] = False
    log(f"הגרסה נטענה ({time.time() - t_load:.1f} שניות)")
    keys.q.clear()
    rrec = ReplyRec()
    # a new run starts clean: no lines, note or result of the previous one on the page (Ori 15/12 11:50)
    S.update(running=True, pre=True, tele={}, note="", last=None, current=dict(entry, started=time.time() + 1.0, dir=None))
    log("מצלם שנייה לפני ההמראה")
    t_pre = time.time()
    while time.time() - t_pre < 1.0:                     # camera only: no packets beyond the usual keep-alive
        if keys.q:                                       # stopped before takeoff: nothing flew, nothing to pack
            keys.q.clear(); rrec.stop.set(); S.update(running=False, pre=False); log("בוטל לפני ההמראה"); return
        time.sleep(0.02)
    S["pre"] = False
    # the infrastructure films, runs and packs: takeoff (flag, ARM gesture or anything else) is the code's own
    S["current"]["started"] = time.time()
    if program == "manual":                              # the page's values, kept with the run
        import manual
        entry["params"] = manual.clean(params or {})
        entry["label"] += " | " + manual.label(entry["params"])
        S["current"]["label"] = entry["label"]
    return _run_code(program, entry, mod, src, secs, trim, rrec)


def _run_code(program, entry, mod, src, secs, trim, rrec=None):
    out_dir, reason = None, ""
    log(f"המראה: {entry['label']} | לפי הקוד: {secs:.0f} שניות, נטייה {trim:+d}")
    try:
        if program in REF_FILES:
            ref = cv2.imread(os.path.join(HERE, REF_FILES[program]))
            reason, out_dir = ref_hover.fly(drone, video, secs, ref_hover.Control(pitch_trim=trim), ref_hover.RefTracker(ref), keys,
                                            takeoff=REF_TAKEOFF.get(program, "program"))
        elif program == "orb":
            reason, out_dir = rise10.hover_flight(drone, video, secs, trim, keys)
        elif program == "dir":
            import chancheck
            reason, out_dir = chancheck.fly(drone, video, keys)
        elif program == "lift":
            import lift
            reason, out_dir = lift.fly(drone, video, keys)
        elif program == "hop":
            import hop
            reason, out_dir = hop.fly(drone, video, keys)
        elif program == "manual":
            import manual
            reason, out_dir = manual.fly(drone, video, keys, entry.get("params") or {})
        else:                                    # as in its main(): controller, matcher, run_loop, then its landing
            # the trim is the code's choice: newer versions say it (default_flight_trim / persist_trim), older ones
            # load trim.json as their main() does (Yaron's console change on his branch, 7f94b990)
            trim_vec = mod.default_flight_trim(False) if hasattr(mod, "default_flight_trim") else mod.load_trim()
            ctrl = mod.WallHoverControl(pitch_bias=trim, trim=trim_vec)
            kw = {"settle": code_default(src, "--settle", 2.0)} if "--settle" in src else {}
            import inspect
            if "persist_trim" in inspect.signature(mod.run_loop).parameters:
                kw["persist_trim"] = False
            reason, out_dir = mod.run_loop(drone, video, secs, ctrl, os.path.join(HERE, "wall_flow_v3.py"), keys, fly=True, **kw)
            # Landing ownership: calibration returns landed:/emergency: after initiating termination.
            rs = str(reason or "")
            if rs == "stop" or rs.startswith("emergency:") or rs.startswith("stop"):
                try:
                    drone.emergency()
                except Exception:
                    pass
            elif rs.startswith("landed:"):
                pass  # already terminated without killing the shared sender
            else:
                land_like_code()
            # Expose latest calibration trial for operator labeling (Hebrew UI).
            try:
                S["pending_calibration"] = _pending_calibration_from_dir(out_dir, reason, entry)
            except Exception as e:
                log("calibration pending update failed: " + repr(e)[:120])
    except BaseException as e:                           # also SystemExit from a program's die()
        reason = "שגיאה בקוד: " + repr(e)
        log(traceback.format_exc()[-600:])
        try:
            land_like_code()
        except Exception:
            drone.emergency()
    drone.armed = False
    try:
        del drone.press                                  # back to the class method
    except AttributeError:
        pass
    out_dir = out_dir or (S["current"] or {}).get("dir")
    held = next((ln.split("held", 1)[1].split("|")[0].strip() for ln in reversed(S["log"]) if "held" in ln), "")
    entry.update(result=str(reason), held=held, id=os.path.basename(out_dir) if out_dir else "", airtime=round(time.time() - S["current"]["started"], 1))
    S["last"] = dict(id=entry["id"], airtime=entry["airtime"], result=entry["result"], held=held)   # shown when it ends
    try:
        cs = rrec.cam_summary() if rrec else None
        if cs:
            entry["cam"] = cs
            log(f"מצלמה בריצה: {cs['fps']} תמונות בשנייה בממוצע (הכי נמוך {cs['fps_min']:.0f}, {cs['slow_pct']}% מהזמן מתחת ל-15) | צופים בווידאו: {cs['viewers']}")
        if rrec:
            rrec.save(out_dir)
    except Exception as e:
        log("drone_reply.csv: " + repr(e)[:100])
    S.update(running=False)
    log("נחת: " + str(reason))
    if out_dir and os.path.isdir(out_dir):
        threading.Thread(target=pack, args=(entry, out_dir), daemon=True).start()
    else:
        runs = load_runs(); runs.append(entry); save_runs(runs)


_rise_note = rise10.note
rise10.note = ref_hover.note = lambda m: (_rise_note(m), log(m))[0]

PAGE = """<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8"><title>רחפן - הרצות</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 body{font-family:system-ui,Arial;margin:0;background:#14171c;color:#e8eaed}
 .page{max-width:1180px;margin:0 auto;padding:10px}
 .bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;background:#1f242c;border-radius:10px;padding:10px;margin-bottom:10px}
 select,input{font-size:16px;padding:9px;border-radius:8px;border:1px solid #3a4150;background:#14171c;color:#e8eaed}
 select#prog{flex:1;min-width:260px}input{width:64px}
 label{font-size:13px;color:#cfd6e4;display:flex;flex-direction:column;gap:2px}
 button{font-size:17px;font-weight:700;padding:11px 16px;border-radius:10px;border:0;color:#fff;cursor:pointer}
 button:disabled{background:#3a4150 !important;color:#8b93a3;cursor:default}
 #fly{background:#2fa84f}#stop{background:#e03e3e}#land{background:#b7791f}.small{font-size:13px;padding:8px 10px;background:#2b3340;font-weight:500}
 .live{display:grid;grid-template-columns:minmax(0,1fr);gap:10px}
 @media(min-width:900px){.live{grid-template-columns:minmax(0,3fr) minmax(0,2fr)}}
 img#cam{display:block;width:100%;max-height:60vh;object-fit:contain;border-radius:10px;background:#000}
 .card{background:#1f242c;border-radius:10px;padding:10px 12px}
 h2{font-size:14px;margin:0 0 8px;color:#aab;font-weight:600}
 #status{font-size:17px;font-weight:700;margin-bottom:8px}
 table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:5px 6px;text-align:right;border-bottom:1px solid #2b3340;vertical-align:top}
 th{color:#aab;font-weight:600}.num{direction:ltr;text-align:left;font-family:Consolas,monospace}
 .kv{display:grid;grid-template-columns:auto 1fr;gap:3px 10px;font-size:14px}.kv b{color:#aab;font-weight:500}.kv span{direction:ltr;text-align:right;font-family:Consolas,monospace}
 #log{font-family:Consolas,monospace;font-size:12px;background:#0f1216;border-radius:8px;padding:8px;height:110px;overflow:auto;direction:ltr;text-align:left;white-space:pre-wrap;margin-top:8px}
 .note{font-size:13px;color:#f0b429;margin:6px 2px}
 tr.run{cursor:pointer}tr.run:hover{background:#232c3d}
 video{width:100%;max-height:50vh;border-radius:10px;background:#000;margin-top:8px}
 a{color:#7fb0ff}
 .quad{position:relative;width:210px;height:170px;margin:4px auto}
 .mot{position:absolute;width:62px;height:62px;border-radius:50%;display:flex;flex-direction:column;align-items:center;justify-content:center;font-size:12px;font-weight:700;border:2px solid #3a4150}
 .mot span{font-size:16px;direction:ltr}
 .body{position:absolute;left:83px;top:63px;width:44px;height:44px;border-radius:8px;background:#2b3340;display:flex;align-items:center;justify-content:center;font-size:20px}
 .nose{position:absolute;left:96px;top:0;font-size:12px;color:#aab}
 .sticks{display:grid;grid-template-columns:auto 1fr auto;gap:3px 8px;font-size:13px;align-items:center}
 .sbar{height:10px;background:#14171c;border-radius:5px;position:relative}.sbar i{position:absolute;top:0;height:10px;border-radius:5px}
 .mixnote{font-size:11px;color:#8b93a3;margin-top:4px}
 .dpics{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px}.dpics img{width:100%;border-radius:8px;background:#000;min-height:120px}
 .dinfo{font-size:12px;color:#cfd6e4;margin:6px 0;direction:ltr;text-align:left;font-family:Consolas,monospace}
 .dtw{max-height:48vh;overflow:auto;padding:4px}table.dtab{font-size:12px;font-family:Consolas,monospace;direction:ltr}
 table.dtab th,table.dtab td{padding:3px 6px;white-space:nowrap;text-align:right}table.dtab th{position:sticky;top:0;background:#1f242c}
 table.dtab tr{cursor:pointer}table.dtab tr:hover td{background:#232c3d}table.dtab tr.sel td{background:#2f3d24}
 table.dtab td.bad{color:#f25757;font-weight:700}table.dtab td.newref{color:#f0b429;font-weight:700}
 table.dt{font-size:12px;font-family:Consolas,monospace;width:100%}table.dt td,table.dt th{padding:1px 4px;text-align:right}table.dt tr.now td{background:#2f3d24}
 td.slow{color:#f25757;font-weight:700}
 .mrow{display:flex;gap:10px;flex-wrap:wrap;align-items:flex-end;margin-top:8px}.mrow input{width:80px;direction:ltr}
 table.pt tr.pr{cursor:pointer}table.pt tr.pr:hover{background:#232c3d}table.pt tr.sel{background:#1f3a2a !important}
 table.pt tr.rr td{background:#161b22;font-size:13px}table.pt tr.rr{cursor:pointer}table.pt tr.rr:hover td{background:#232c3d}
 table.pt tr.rh td{background:#161b22;color:#8b93a3;font-size:12px}.selp{font-size:15px;font-weight:700;color:#cfe8d6;flex:1;min-width:200px}
 .rctl{display:flex;gap:6px;align-items:center;margin-top:6px;flex-wrap:wrap}.rctl button{padding:6px 10px;font-size:14px;background:#2b3340}.rctl button.fr{background:#35507a}.rctl button.sec{background:#4a3a6b}#rpp{background:#2fa84f;min-width:100px}#rpp.on{background:#b7791f}.rctl select{padding:5px;font-size:14px}
 .flow{display:block}
 table.lt{width:100%;border-collapse:collapse;font-size:13px;direction:ltr}table.lt td,table.lt th{text-align:left;padding:4px 6px;border-bottom:1px solid #2a303a;vertical-align:top}
 table.lt tr.bh td{background:#211f38;padding-top:8px}table.lt td.fk{color:#aab;white-space:nowrap}table.lt td.chg{background:#5a4a12}
 .dn{color:#f0b429;font-size:12px}.sm{color:#3ccf5a;font-size:12px}
 .fcol h3{font-size:13px;margin:0 0 6px;color:#cfd6e4;font-weight:600}
 .fb{border-radius:10px;padding:8px 10px;border:1px solid #3a4150;background:#1a1f27}
 .fb.code{border-color:#5b4fc4;background:#211f38}.fb.end{border-color:#b55a3a;background:#2e1f1a}
 .fb .ft{font-weight:700;font-size:14px}.fb .tm{font-size:12px;color:#aab;margin-left:8px;direction:ltr;display:inline-block}
 .fb ul{margin:4px 0 0;padding-left:18px;padding-right:0;font-size:13px;direction:ltr}.fb li{text-align:left;font-size:13px;margin:1px 0}
 .fb li b{font-weight:600;color:#cfd6e4}.fb .sg{unicode-bidi:isolate;display:inline}.fb .cd{direction:ltr;unicode-bidi:isolate;display:inline;font-family:Consolas,monospace;font-size:12px}
 .fb.slot{border-color:#5b4fc4;background:#211f38}.fb.empty{opacity:.55}
 .fb .tm{font-size:12px}.fb li.chg{background:#5a4a12;border-radius:4px}
 .fb .nt{font-size:11px;color:#8b93a3;direction:ltr;text-align:left;margin-top:4px;white-space:pre-wrap}
 .farr{text-align:center;color:#6b7383;font-size:14px;line-height:12px;margin:2px 0}
.dtab tr.ground td{background:#3a1d1d}.dtab tr.air td{background:#173a24}.dtab tr.sel td{outline:2px solid #7fb0ff}
</style></head><body><div class="page">
<div class="bar">
 <select id="prog" dir="ltr" style="display:none"></select>
 <span id="selp" class="selp"></span>
 <button id="fly" onclick="runStop()">הרצה</button>
 <button id="stop" onclick="key('stop')">כבה מנועים (רווח)</button>
 <a id="histlink" href="/?decisions" target="_blank" style="font-size:14px">הסרטונים, הלוגים וההחלטות ↗</a>
 <button class="small" onclick="post('/refresh')">רענן קומיטים</button>
 <button class="small" id="calib" onclick="post('/calibrate')" title="רק על משטח ישר, מנועים כבויים. 3 שניות לא להזיז">כייל (על הרצפה)</button>
 <button class="small" id="w_drone" onclick="post('/wifi',{to:'drone'})">התחבר לרחפן</button>
 <span id="lamps" style="display:flex;gap:6px"></span>
 <span id="net" style="font-size:13px;color:#aab"></span>
</div>
<div class="note" id="note"></div>
<div class="note" id="upl" style="color:#7fb0ff"></div>
<div class="note" id="runmsg" style="color:#f0b429;font-weight:600"></div>
<div class="live">
 <div><img id="cam" alt="וידאו חי מהרחפן"><div id="rvbox" style="position:relative"><video id="rv" style="display:none;width:100%;max-height:60vh;border-radius:10px;background:#000" playsinline></video>
 <canvas id="rvo" style="display:none;position:absolute;left:0;top:0;pointer-events:none"></canvas></div>
 <div id="rctl" class="rctl" style="display:none" dir="ltr">
  <button class="sec" onclick="seek(-1)" title="שנייה אחורה (Shift+←)">⏪ 1s</button>
  <button class="fr" onclick="step(-1)" title="תמונה אחורה (←)">◀ frame</button>
  <button id="rpp" onclick="playPause()" title="עצירה / המשך (P)">⏸ Pause</button>
  <button class="fr" onclick="step(1)" title="תמונה קדימה (→)">frame ▶</button>
  <button class="sec" onclick="seek(1)" title="שנייה קדימה (Shift+→)">1s ⏩</button>
  <select id="rspd" onchange="setSpeed(this.value)" title="מהירות"><option value="f1">תמונה בשנייה</option><option value="f2">2 תמונות בשנייה</option><option value="f5">5 תמונות בשנייה</option><option value="0.1">x0.1</option><option value="0.25">x0.25</option><option value="0.5">x0.5</option><option value="1" selected>x1</option><option value="2">x2</option></select>
  <input id="rpos" type="range" min="0" max="1000" value="0" style="flex:1;width:auto" oninput="const v=$('rv'); if(isFinite(v.duration)) v.currentTime=this.value/1000*v.duration">
  <span id="rtime" class="num" style="min-width:90px"></span>
 </div>
  <div id="decs" style="display:none"><h2 style="margin-top:8px;font-size:15px">ההחלטות האחרונות של הקוד</h2><div id="decsum" class="mixnote"></div>
   <table class="dt" dir="ltr"><thead><tr><th>t (s)</th><th>gap ms</th><th>phase</th><th>roll</th><th>pitch</th><th>thr</th><th>yaw</th><th>proc ms</th><th>age ms</th></tr></thead><tbody id="decrows"></tbody></table></div>
 <div id="rref" style="display:none;margin-top:6px"><div class="mixnote">תמונת הייחוס שהתוכנית השתמשה בה ברגע הזה (מהתמונות שהיא שמרה): <span id="rreft"></span></div>
  <img id="refimg" style="width:50%;border-radius:8px;border:2px solid #3ccf5a"></div>
</div>
 <div class="card"><div id="status">מתחבר...</div>
  <h2>הריצה הנוכחית</h2><div class="kv" id="cur"></div>
  <div id="camrate" style="margin-top:4px;font-size:14px"></div>
  <div id="curlink" style="margin-top:6px"></div>
  <div id="histbits"><h2 style="margin-top:10px">מה הקוד פוקד עכשיו</h2><div id="mix"></div>
  <h2 style="margin-top:10px">הקופסה השחורה</h2><div class="kv" id="tele"></div>

  <div id="log"></div></div></div>
</div>
<div class="card" id="mancard" style="margin-top:10px;display:none"><h2>הטסה בערכים קבועים + נעילה על השטיח</h2>
 <div class="mixnote">1) ARM. 2) הערכים הקבועים למשך "שניות לפני הנעילה". 3) נעילה: כשהתמונה חדה (באוויר) הפריים הוא הייחוס ומרכזו נקודת הנעילה (צלב ירוק בווידאו). 4) ריחוף: הקוד מחזיק את הנקודה במרכז התמונה, נקודה מימין = roll ימינה (kx), נקודה למטה = pitch אחורה (ky), מעל הערכים הקבועים; גז = "גז בריחוף". אם הרחפן מתקן לכיוון ההפוך, שים ערך שלילי. אין נעילה תוך 2 שניות = נחיתה. הנקודה אבדה = נעילה חדשה על הנקודה הבאה שחדה (המטרה ריחוף יציב); שנייה שלמה בלי נקודה = נחיתה. 5) נחיתה אוטומטית. </div>
 <div class="mixnote">ARM, ואז הערכים האלה קבועים כל הזמן שבחרת, ואז ירידה איטית בלי דגל נחיתה: אותם roll / pitch / yaw, הגז עובר תוך חצי שנייה ל"גז ירידה" ונשאר שם "שניות ירידה", ואז כיבוי. סטייה מ-128 בכל ערוץ: thr חיובי = למעלה, roll שלילי = שמאלה, pitch שלילי = אחורה, yaw חיובי = סיבוב ימינה. רווח = כיבוי מיידי.</div>
 <div class="mrow">
  <label>thr (גז)<input id="m_thr" type="number" value="50" step="1"></label>
  <label>roll (ימינה/שמאלה)<input id="m_roll" type="number" value="-15" step="1"></label>
  <label>pitch (קדימה/אחורה)<input id="m_pitch" type="number" value="-25" step="1"></label>
  <label>yaw (סיבוב)<input id="m_yaw" type="number" value="0" step="1"></label>
  <label>שניות לפני הנעילה<input id="m_secs" type="number" value="1" step="any"></label>
  <label>שניות ריחוף נעול (0 = בלי)<input id="m_hover" type="number" value="3" step="any"></label>
  <label>גז בריחוף<input id="m_hthr" type="number" value="0" step="1"></label>
  <label>תיקון ימינה/שמאלה kx<input id="m_kx" type="number" value="0.15" step="any"></label>
  <label>תיקון קדימה/אחורה ky<input id="m_ky" type="number" value="0.15" step="any"></label>
  <label>גז ירידה<input id="m_dthr" type="number" value="-30" step="1"></label>
  <label>שניות ירידה<input id="m_down" type="number" value="3" step="any"></label>
  <button id="m_go" onclick="manualRun()" style="background:#2fa84f">הרצה עם הערכים האלה</button>
 </div>
</div>
<div id="decpage" style="display:none">
 <div class="bar"><a href="/">← למסך ההרצה</a><b>כל הריצות</b><span class="mixnote">לחיצה על ריצה: הסרטון, הלוג וההחלטות שלה מופיעים מתחת לטבלה</span></div>
 <div class="card" style="max-height:38vh;overflow:auto;padding:0"><table class="pt" id="runtab" dir="ltr" style="width:100%">
  <thead><tr><th>run</th><th>length</th><th>result</th><th>git</th><th>version date</th><th>description</th><th>video</th></tr></thead><tbody id="runrows"></tbody></table></div>
 <div id="runhead" class="selp" style="margin:10px 0 4px"></div>
 </div>
<div id="decview" style="display:none">
 <div class="card" style="margin-top:10px"><h2>המסלול: רחפן מושלם במעבדה סגורה, שעושה בדיוק ומיד מה שהקוד ביקש <span class="mixnote">(קו כחול = הרחפן המושלם: בלי השהיה, בלי רוח, רק פיזיקה; נקודות כתומות = מה שנמדד בתמונה, רק במדידה אבסולוטית; קו לבן = ההחלטה הנבחרת)</span></h2>
  <canvas id="trajc" style="width:100%;height:330px;display:block"></canvas>
  <div class="mixnote" id="trajnote"></div></div>
 <div class="card" style="margin-top:10px"><h2>כל ההחלטות של הריצה <span class="mixnote">(לחיצה על שורה: התמונה שנמדדה, הייחוס, והסרטון קופץ לרגע הזה. חצים למעלה / למטה = החלטה קודמת / הבאה)</span></h2></div>
 <div class="dpics">
  <div class="card"><h2>התמונה שעליה נמדדה ההחלטה</h2><div style="position:relative"><img id="dfimg" onload="decArrow()" style="display:block"><canvas id="dfarr" style="position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none"></canvas></div><div class="dinfo" id="dfinfo"></div></div>
  <div class="card"><h2>תמונת הייחוס שאליה הושוותה</h2><img id="drimg"><div class="dinfo" id="drinfo"></div></div>
 </div>
 <div class="card dtw"><table class="dtab"><thead><tr><th>#</th><th>t</th><th>frame</th><th>age ms</th><th>proc ms</th><th>ref</th><th>ref reason</th><th>state</th><th>valid</th><th>method</th><th>inliers</th><th>x</th><th>y</th><th>s</th><th>roll</th><th>pitch</th><th>thr</th><th>yaw</th><th>phase</th><th title="pose_mode: ABSOLUTE / RELATIVE / LOCAL">pose</th><th title="time_since_absolute_ms: 1000 = the code lands">since abs ms</th><th title="time_since_usable_visual_ms">since visual ms</th><th title="the sticks in words: pitch - = back, roll + = right, thr + = up, yaw + = turn right; slight under 20, strong from 50">command</th></tr></thead><tbody id="drows"></tbody></table></div>
 <div class="mixnote" id="dsum"></div>
</div>
<div class="card" style="margin-top:10px;border:2px solid #b7791f;display:none" id="calpanel"><!-- hidden: a different algorithm (Ori 15/12) -->
 <h2>כיול גז המראה — תוצאה פיזית</h2>
 <div class="mixnote">מדרגות: +20…+60. ייעוץ בלבד. לא מריץ ניסוי נוסף לבד. סמן תוצאה לפני הניסיון הבא.</div>
 <div id="calask" style="display:none;margin:8px 0;padding:10px;background:#2e2410;border-radius:8px">
  <div style="font-size:18px;font-weight:700;margin-bottom:8px">מה קרה בפועל בהמראה?</div>
  <div class="kv" id="calaskmeta"></div>
  <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:10px">
   <button class="small" style="background:#5a2626" onclick="calLabel('GROUNDED')">לא התרומם בכלל</button>
   <button class="small" style="background:#1f5f33" onclick="calLabel('LIFTED')">התרומם בצורה תקינה</button>
   <button class="small" style="background:#b7791f" onclick="calLabel('EXCESSIVE')">התרומם אבל נסחף או התרסק</button>
   <button class="small" onclick="calLabel('UNKNOWN')">לא בטוח</button>
  </div>
 </div>
 <div class="kv" id="calbox"></div>
 <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px">
  <button class="small" onclick="calNewSession()">סשן סוללה חדש</button>
  <button class="small" onclick="calReset()">איפוס כיול ל-+20</button>
 </div>
 <h2 style="margin-top:12px">היסטוריית כיול</h2>
 <table><thead><tr><th>טיסה</th><th>גז</th><th>פיזי</th><th>ראייה</th><th>כשירות</th><th>TX</th></tr></thead><tbody id="calhist"></tbody></table>
</div>
<div class="card" id="progcard" style="margin-top:10px"><h2>תוכניות</h2>
 <div class="mixnote">שורה לכל גרסה. לחיצה על תוכנית בוחרת אותה להרצה ופותחת את כל ההרצות שלה. לחיצה על הרצה מנגנת אותה.</div>
 <table class="pt"><thead><tr><th>קומיט</th><th>מתי</th><th>של מי</th><th>מה</th><th>הרצות</th><th>הכי טוב</th><th>אחרונה</th></tr></thead><tbody id="progs"></tbody></table>
 </div>
</div>
<script>
const $=id=>document.getElementById(id); let lastLog='', lastProgs='', lastRuns='';
const DECMODE=location.search.indexOf('decisions')>=0;
let API='', CTL='';   // CTL: the console on this PC, only for commands and the live run state (server page on the drone PC)
const post=(u,b)=>fetch((CTL||API)+u,{method:'POST',body:JSON.stringify(b||{})});
async function calLabel(physical){ const pend=(window._calPend||{}); const trial_id=pend.trial_id; if(!trial_id){ $('runmsg').textContent='אין trial לסימון'; return; }
 const r=await post('/calibration',{action:'label',trial_id,physical}); drawCal(await r.json()); }
async function calReset(){ if(!confirm('לאפס את מאגר הכיול ולהתחיל מ-+20? פעולה הרסנית.')) return;
 drawCal(await (await post('/calibration',{action:'reset',confirm:true})).json()); }
async function calNewSession(){ const b=prompt('מזהה סוללה/סשן (אופציונלי)')||''; drawCal(await (await post('/calibration',{action:'new_session',battery:b})).json()); }
function drawCal(c){ if(!$('calbox')) return; window._lastCal=c; const pend=(c&&c.pending)||null; window._calPend=pend;
 if($('calask')){ if(pend&&pend.trial_id&&(pend.physical_outcome==='UNKNOWN'||!pend.physical_outcome)){ $('calask').style.display='block';
   $('calaskmeta').innerHTML=kv({'טיסה':pend.flight_id,'גז שנבדק':pend.throttle_offset,'תוצאת מעקב':pend.termination_reason,'TX מאומת':pend.tx_verified?'כן':'לא','פריימים זזים':pend.n_valid_moving_frames,'קומיט':pend.commit});
 } else { $('calask').style.display='none'; } }
 if(!c||!c.ok){ $('calbox').innerHTML=kv({'סטטוס':(c&&c.error)||'אין'}); if($('calhist')) $('calhist').innerHTML=''; return; }
 const r=c.recommendation||{};
 $('calbox').innerHTML=kv({'ייעוץ בלבד':'כן','מועמד נוכחי':r.current_candidate||r.next_probe,'תוצאה קודמת':r.previous_outcome,'probe הבא':r.next_probe,'סטטוס':r.status,'המלצה':r.recommended_offset,'לא מספיק (מקס)':r.highest_insufficient,'סיבה':r.reason,'ניסויים':c.n_trials,'כשירים':c.n_eligible,'מאגר':c.store,'נדרש סימון':r.operator_confirmation_required?'כן':'לא','לבדיקה':r.review_required?'כן':'לא'});
 if($('calhist')){ $('calhist').innerHTML=(c.recent_trials||[]).slice().reverse().map(x=>'<tr><td class="num">'+esc(x.flight_id)+'</td><td class="num">'+esc(x.throttle_offset)+'</td><td>'+esc(x.operator_physical_outcome||x.physical_outcome)+'</td><td>'+esc(x.vision_quality)+'</td><td>'+esc(x.eligibility)+'</td><td class="num">'+esc(x.tx_verified)+'</td></tr>').join(''); }
}

const key=k=>{ if(!VIEW) post('/key',{k}); };
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let isRunning=false; let VIEW=!!window.VIEW;
function viewOnly(){ ['stop','w_drone'].forEach(i=>$(i)&&$(i).remove()); document.querySelectorAll('button.small').forEach(b=>b.remove()); }
if(VIEW){   // server page. On the PC connected to the drone (its console answers): connect / run / stop from here (Ori 15/12);
            // everything shown (runs, videos, decisions, analysis) still comes from the server. Anywhere else: view only.
 document.querySelectorAll('button').forEach(b=>b.style.visibility='hidden');
 const ac=new AbortController(); setTimeout(()=>ac.abort(),1500);
 fetch('http://localhost:8765/ping',{cache:'no-store',signal:ac.signal}).then(r=>r.ok&&r.json())
  .then(j=>{ if(j&&j.console){ CTL='http://localhost:8765'; VIEW=false; lastProgs=''; $('cam').src=CTL+'/stream'; } })   // live picture with no server delay (Ori 11:25)
  .catch(()=>{}).finally(()=>{ if(VIEW) viewOnly(); document.querySelectorAll('button').forEach(b=>b.style.visibility=''); });
}
const MKEYS=['thr','roll','pitch','yaw','secs','hover','hthr','kx','ky','dthr','down'];
if(localStorage.getItem('m_ver')!=='2'){ ['secs','kx','ky'].forEach(k=>localStorage.removeItem('m_'+k)); localStorage.setItem('m_ver','2'); }   // 18:50 tuning: new defaults once
if(localStorage.getItem('m_ver2')!=='3'){ localStorage.removeItem('m_secs'); localStorage.setItem('m_ver2','3'); }   // 18:55: seconds before the lock 1.0 once
MKEYS.forEach(k=>{ const v=localStorage.getItem('m_'+k); if(v!==null) $('m_'+k).value=v;
 $('m_'+k).addEventListener('change',()=>localStorage.setItem('m_'+k,$('m_'+k).value)); });
function manualRun(){
 if(VIEW||isRunning) return;
 isRunning=true; $('m_go').disabled=true;                 // no second run from a double click
 const params={}; MKEYS.forEach(k=>params[k]=+$('m_'+k).value);
 post('/fly',{program:'manual',params});
}
let flyHold=0, flyWas=false;                                             // after a press the button waits for the server (Ori 15/12 09:46)
function runStop(){
 if(mode==='replay'){ const v=$('rv'); if(v.paused&&!stepTimer) playPause(); else live(); return; }   // Play, or Stop = back to live
 if(VIEW||DECMODE) return;                                // the history screen never flies
 if(Date.now()<flyHold) return;                           // a second press right after the first: ignored
 flyHold=Date.now()+2000; flyWas=isRunning; $('fly').disabled=true;
 if(isRunning){ $('fly').textContent='עוצר...';
   post('/key',{k:'land'}).then(r=>r.json()).then(j=>{ if(j&&j.running===false){ isRunning=false; $('note').textContent='הריצה כבר הסתיימה'; } }).catch(()=>{}); return; }
 $('fly').textContent='מתחיל...';
 if($('prog').value) post('/fly',{program:$('prog').value});          // no extra confirmation (Ori): the selected program is shown next to the button
}
document.addEventListener('keydown',e=>{ if(!VIEW&&e.code==='Space'&&!['INPUT','SELECT'].includes(e.target.tagName)){e.preventDefault();key('stop');} });
let RUNS=[], mode='live', rec=null, recRows=[], recHead=[];
let recLog=[], lastRef='', lastLogN=-1;
function live(){ stopSteps(); mode='live'; rec=null; $('decs').style.display='none'; $('decview').style.display='none'; $('rref').style.display='none'; $('rvo').style.display='none'; lastLogN=-1; const v=$('rv'); v.pause(); v.style.display='none'; $('rctl').style.display='none'; $('cam').style.display='block'; }
// replay controls: the video is 20 frames a second, one frame = 0.05 s
const FRAME=0.05;
function seek(sec){ const v=$('rv'); v.currentTime=Math.max(0,Math.min((v.duration||0),v.currentTime+sec)); }
function step(n){ const v=$('rv'); stopSteps(); v.pause(); seek(n*FRAME); rctlShow(); }
// frame-by-frame playing: the browser cannot play slower than about x0.06, so here a timer steps one frame at a time
let stepTimer=null, stepFps=0;
function stopSteps(){ if(stepTimer){ clearInterval(stepTimer); stepTimer=null; } }
function setSpeed(val){
 const v=$('rv'); const wasPlaying=!v.paused||!!stepTimer; stopSteps();
 if(val[0]==='f'){ stepFps=+val.slice(1); v.pause(); if(wasPlaying) startSteps(); }
 else { stepFps=0; v.playbackRate=+val; if(wasPlaying) v.play(); }
 rctlShow();
}
function startSteps(){ const v=$('rv'); stopSteps(); if(v.ended||v.currentTime>=v.duration-FRAME) v.currentTime=0;
 stepTimer=setInterval(()=>{ if(v.currentTime>=v.duration-FRAME){ stopSteps(); rctlShow(); return; } v.currentTime=Math.min(v.duration,v.currentTime+FRAME); },1000/stepFps); rctlShow(); }
function playPause(){ const v=$('rv');
 if(stepFps){ if(stepTimer) stopSteps(); else startSteps(); rctlShow(); return; }
 if(v.paused){ if(v.ended) v.currentTime=0; v.play(); } else v.pause(); }
function rctlShow(){ const v=$('rv'); const playing=!v.paused||!!stepTimer; $('rpp').textContent=playing?'⏸ Pause':'▶ Play'; $('rpp').classList.toggle('on',playing);
 $('rtime').textContent=v.currentTime.toFixed(2)+' / '+(isFinite(v.duration)?v.duration.toFixed(2):'?')+' s';
 if(isFinite(v.duration)&&v.duration>0) $('rpos').value=Math.round(v.currentTime/v.duration*1000); }
['timeupdate','play','pause','seeked','loadedmetadata'].forEach(e=>$('rv').addEventListener(e,rctlShow));
document.addEventListener('keydown',e=>{ if(mode!=='replay'||['INPUT','SELECT'].includes(e.target.tagName)) return;
 if(e.code==='ArrowLeft'){ e.preventDefault(); e.shiftKey?seek(-1):step(-1); }
 else if(e.code==='ArrowRight'){ e.preventDefault(); e.shiftKey?seek(1):step(1); }
 else if(e.code==='KeyP'){ e.preventDefault(); playPause(); } });
async function openRun(i){
 const x=RUNS[i]; $('runmsg').textContent='';
 if(!x||!x.video){ $('runmsg').textContent='לריצה הזו ('+((x&&x.when)||'')+') אין סרטון'+(x&&x.result?' — '+x.result:''); return; }   // text on the page, no browser popup (Ori)
 if(isRunning&&!DECMODE) return;                        // the run screen never replays while something flies
 mode='replay'; rec=x; const v=$('rv'); $('cam').style.display='none'; v.style.display='block'; $('rctl').style.display='flex'; $('rvo').style.display='block';
 v.src=API+'/media/'+x.video;                      // the flight's own video (nothing computed again)
 recLog=[]; if(x.log){ try{ let r=await fetch(API+'/media/'+x.log); if(!r.ok) r=await fetch(API+'/media/'+x.log+'.csv'); recLog=await r.json(); }catch(e){} }
 $('rref').style.display=x.refs&&x.refs.length?'block':'none'; v.currentTime=0;
 recRows=[]; recHead=[];
 if(x.csv){ const t=await (await fetch(API+'/media/'+x.csv)).text(); const L=t.trim().split(/\\r?\\n/); recHead=L[0].split(','); recRows=L.slice(1).map(l=>l.split(',')); }
 showRec(); if(!DECMODE) window.scrollTo({top:0,behavior:'smooth'});
 if(x.dec_frames&&x.csv){ $('decview').style.display='block'; decLoad(x); } else { $('decview').style.display='none'; DD=null; }
}
function recRow(){ if(!recRows.length) return null; const i=Math.min(recRows.length-1,Math.floor($('rv').currentTime*20)); const o={}; recHead.forEach((h,k)=>o[h]=recRows[i][k]); return o; }
function drawArrows(t){
 // only the program's own numbers for this frame: x / y = shift of the picture vs its reference (pixels of its
 // 320x240 frame), s = size vs the reference. Red arrow = the shift (x3), ring = the size change.
 const v=$('rv'), c=$('rvo'); const W=v.clientWidth, H=v.clientHeight; if(!W||!H) return;
 if(c.width!==W||c.height!==H){ c.width=W; c.height=H; }
 const g=c.getContext('2d'); g.clearRect(0,0,W,H);
 if(!t||t.x===undefined||t.x==='') return;
 const k=W/320, x=+t.x, y=+t.y, sc=+t.s||1, cx=W/2, cy=H/2, ex=cx+x*k*3, ey=cy+y*k*3;
 g.lineWidth=4; g.strokeStyle='#ff3030'; g.fillStyle='#ff3030';
 g.beginPath(); g.moveTo(cx,cy); g.lineTo(ex,ey); g.stroke();
 const a=Math.atan2(ey-cy,ex-cx), L=14; if(Math.hypot(ex-cx,ey-cy)>3){ g.beginPath(); g.moveTo(ex,ey);
  g.lineTo(ex-L*Math.cos(a-0.4),ey-L*Math.sin(a-0.4)); g.lineTo(ex-L*Math.cos(a+0.4),ey-L*Math.sin(a+0.4)); g.closePath(); g.fill(); }
 const r0=H*0.18; g.lineWidth=2; g.strokeStyle='rgba(255,255,255,0.7)'; g.beginPath(); g.arc(cx,cy,r0,0,7); g.stroke();
 g.strokeStyle=sc>1?'#ffb020':'#40c0ff'; g.lineWidth=3; g.beginPath(); g.arc(cx,cy,r0*sc,0,7); g.stroke();
 g.font='bold 15px Consolas,monospace'; g.fillStyle='#fff'; g.strokeStyle='#000'; g.lineWidth=3;
 const txt='x '+x.toFixed(1)+'  y '+y.toFixed(1)+'  s '+sc.toFixed(3)+'  ('+(t.phase||'')+')';
 g.strokeText(txt,10,22); g.fillText(txt,10,22);
}
function drawDecisions(){
 // every black-box row is one decision of the code: when, what it sent, how long the picture took, how old it was
 const box=$('decs'); if(!rec||!recRows.length){ box.style.display='none'; return; } box.style.display='block';
 const i=Math.min(recRows.length-1,Math.floor($('rv').currentTime*20)), H=recHead, col=k=>H.indexOf(k);
 const tm=rec.timing; $('decsum').textContent=tm?('כל הריצה: '+tm.decisions+' החלטות, '+tm.per_s+' בשנייה, מרווח חציוני '+tm.gap_med_ms+' ms (p90 '+tm.gap_p90_ms+')'
   +(tm.proc_med_ms!==undefined?' | עיבוד תמונה חציוני '+tm.proc_med_ms+' ms (p95 '+tm.proc_p95_ms+')':'')+(tm.age_med_ms!==undefined?' | גיל מדידה חציוני '+tm.age_med_ms+' ms (p95 '+tm.age_p95_ms+')':'')):'';
 const g=(r,k)=>{ const c=col(k); return c<0||r[c]===undefined?'':r[c]; };
 let h=''; for(let j=Math.max(0,i-9);j<=i;j++){ const r=recRows[j], p=recRows[j-1];
  const gap=p?Math.round((parseFloat(g(r,'t'))-parseFloat(g(p,'t')))*1000):'';
  const pr=g(r,'processing_duration_ms'), ag=g(r,'measurement_age_ms');
  const pv=pr===''?'':Math.round(+pr), av=ag===''?'':Math.round(+ag);
  h+='<tr'+(j===i?' class="now"':'')+'><td>'+esc(g(r,'t'))+'</td><td>'+gap+'</td><td>'+esc(String(g(r,'phase')).slice(0,10))+'</td><td>'+esc(g(r,'roll'))+'</td><td>'+esc(g(r,'pitch'))+'</td><td>'+esc(g(r,'thr'))+'</td><td>'+esc(g(r,'yaw'))+'</td>'
   +'<td'+(pv!==''&&pv>100?' class="slow"':'')+'>'+pv+'</td><td'+(av!==''&&av>300?' class="slow"':'')+'>'+av+'</td></tr>'; }
 $('decrows').innerHTML=h;
}
function showRec(){
 const x=rec; if(!x) return;
 { const t=recRow()||{}; drawMix(t.roll, t.pitch, t.thr, t.yaw); drawArrows(t); }
 { const ft=parseFloat((recRow()||{}).t||$('rv').currentTime);       // the program's own time of this frame
   const R=x.refs||[]; let ri=0; R.forEach((r,k)=>{ if(r[0]<=ft+0.001) ri=k; }); const r=R[ri];
   if(r&&r[1]!==lastRef){ lastRef=r[1]; $('refimg').src=API+'/media/'+r[1];
     $('rreft').textContent='ייחוס מספר '+(ri+1)+' מתוך '+R.length+' (נלקחה ב-'+r[0].toFixed(2)+' שניות)'; }
   const L=recLog.filter(l=>l[0]<=ft); if(L.length!==lastLogN){ lastLogN=L.length;
     $('log').textContent=L.map(l=>'+'+l[0].toFixed(1)+'s  '+l[1]).join('\\n'); $('log').scrollTop=1e9; } }
 $('cur').innerHTML=kv({'קומיט':x.commit||x.program,'מה רץ':x.label,'מתי':x.when,'שניות (קוד)':x.secs,'נטייה (קוד)':x.trim,'איך נגמר':x.result,'החזיק':x.held});
 const t=recRow()||{};
 const pick={'זמן':t.t,'שלב':t.phase,'יש תמונה':t.ok==='1'?'כן':(t.ok==='0'?'לא':''),'הצידה (px)':t.x,'גובה (px)':t.y,'גודל':t.s,'נקודות':t.n,'סיבוב':t.yaw,'גלגול':t.roll,'עלרוד':t.pitch,'גז':t.thr,
   'עיבוד התמונה (ms)':t.processing_duration_ms,'גיל המדידה (ms)':t.measurement_age_ms};
 drawDecisions();
 Object.keys(pick).forEach(k=>{ if(pick[k]===undefined||pick[k]==='') delete pick[k]; });
 $('tele').innerHTML=Object.keys(pick).length?kv(pick):'<b>אין קופסה שחורה לריצה הזו</b><span></span>';
 const v=$('rv'); $('status').textContent='צפייה בריצה '+x.when+' | '+v.currentTime.toFixed(1)+' / '+(isFinite(v.duration)?v.duration.toFixed(1):'?')+' שניות'; $('status').style.color='#7fb0ff';
}
$('rv').addEventListener('timeupdate',()=>{ if(mode==='replay') showRec(); });
const recBtn=()=>{ if(mode!=='replay') return; const v=$('rv'); const p=v.paused&&!stepTimer; $('fly').textContent=p?'Play':'Stop'; $('fly').style.background=p?'#2f6fed':'#b7791f'; };
['play','playing','pause','ended'].forEach(e=>$('rv').addEventListener(e,recBtn));
$('rv').addEventListener('ended',()=>{ if(mode==='replay') showRec(); });
function drawMix(r,p,t,y){
 const el=$('mix'); if([r,p,t,y].every(v=>v===undefined||v===null||isNaN(v))){ el.innerHTML='<div class="mixnote">יופיע כשהקוד ישלח פקודות</div>'; return; }
 r=+r||0; p=+p||0; t=+t||0; y=+y||0;
 // stick offsets from 128. pitch negative = lean back (nose up: front motors faster), roll positive = right (left motors faster)
 const M={FL:t-p+r, FR:t-p-r, RL:t+p+r, RR:t+p-r};
 const col=v=>{const a=Math.min(1,Math.abs(v)/60); return v>=0?'rgba(60,207,90,'+(0.15+0.75*a)+')':'rgba(242,87,87,'+(0.15+0.75*a)+')';};
 const mot=(k,name,x,yy)=>'<div class="mot" style="left:'+x+'px;top:'+yy+'px;background:'+col(M[k])+'">'+name+'<span>'+(M[k]>0?'+':'')+Math.round(M[k])+'</span></div>';
 const yawTxt=y?('<div class="body" title="סיבוב">'+(y>0?'↻':'↺')+'</div>'):'<div class="body">·</div>';
 const bar=(name,v,txt)=>{const w=Math.min(50,Math.abs(v)/127*50); return '<span>'+name+'</span><div class="sbar"><i style="background:'+(v>=0?'#3ccf5a':'#f25757')+';'+(v>=0?'left:50%':'right:50%')+';width:'+w+'%"></i></div><span style="direction:ltr">'+(v>0?'+':'')+Math.round(v)+' '+txt+'</span>';};
 el.innerHTML='<div class="sticks">'+bar('גז',t,t>0?'למעלה':(t<0?'למטה':''))+bar('עלרוד',p,p<0?'אחורה':(p>0?'קדימה':''))+bar('גלגול',r,r>0?'ימינה':(r<0?'שמאלה':''))+bar('סיבוב',y,y>0?'ימינה':(y<0?'שמאלה':''))+'</div>'
  +'<div class="mixnote">מה שהקוד שלח לשלט בתמונה הזו: סטייה מ-128 בכל מקל (מהקופסה השחורה).</div>';
}
const kv=o=>Object.entries(o).map(([k,v])=>'<b>'+esc(k)+'</b><span>'+esc(v)+'</span>').join('');
let runsT=0, PROGS=[], openP=null, userPicked=false;
async function runs(){
 if(Date.now()-runsT<3000) return; runsT=Date.now();
 const r=await (await fetch(API+'/runs')).json(); const j=JSON.stringify(r); if(j===lastRuns) return; lastRuns=j;
 RUNS=r; drawProgs();
}
const held=x=>parseFloat(String(x.held||'0'))||0;
function runRow(x,i){
 const pv=x.params?' <span class="num" style="color:#7fb0ff">['+esc('thr '+x.params.thr+' roll '+x.params.roll+' pitch '+x.params.pitch+' yaw '+x.params.yaw+' '+x.params.secs+'s'+(x.params.dthr!==undefined?' descent '+x.params.dthr+' for '+x.params.down+'s':(x.params.down!==undefined?' down '+x.params.down+'s':'')))+']</span>':'';
 const tm=x.timing, tv=tm?' <span class="num" style="color:#aab">['+tm.per_s+'/s'+(tm.proc_med_ms!==undefined?' proc '+tm.proc_med_ms+'ms':'')+(tm.age_med_ms!==undefined?' age '+tm.age_med_ms+'ms':'')+']</span>':'';
 return '<tr class="rr" onclick="openRun('+i+')"><td></td><td class="num">'+esc(x.when)+'</td><td>'+esc(x.result)+pv+tv+'</td><td class="num">'+esc(x.held)+'</td><td colspan="3">'+
  (x.video?'<span style="color:#7fb0ff">▶ וידאו</span> ':'')+(x.log?'<a href="'+API+'/media/'+x.log+(window.VIEW?'.csv':'')+'" target="_blank" onclick="event.stopPropagation()">לוג</a> ':'')+
  (x.csv?'<a href="'+API+'/media/'+x.csv+'" target="_blank" onclick="event.stopPropagation()">CSV</a> ':'')+(x.reply_csv?'<a href="'+API+'/media/'+x.reply_csv+'" target="_blank" onclick="event.stopPropagation()" title="תשובות הרחפן בזמן הריצה">תשובות</a> ':'')+(x.reference?'<a href="'+API+'/media/'+x.reference+'" target="_blank" onclick="event.stopPropagation()">ייחוס</a>':'')+'</td></tr>';
}
function pickProg(k){                                    // choose the program to run, and open / close its runs
 if(isRunning&&!DECMODE) return;
 const sel=$('prog'); const p=PROGS.find(p=>progKey(p)===k||p.key===k);
 if(p&&[...sel.options].some(o=>o.value===p.key)){ sel.value=p.key; userPicked=true; }
 openP=(openP===k)?null:k; if(mode==='replay') live(); drawProgs();
}
// a run belongs to the exact version it ran on: program + commit (one commit = one program)
const OURS_KEYS=()=>new Set(PROGS.filter(p=>p.who==='שלנו').map(p=>p.key));
const pCommit=p=>String(p.sha||'').split(' ')[0];
const ours=x=>OURS_KEYS().has(x.program)||/^[a-z]+$/.test(x.program);
const sameC=(a,b)=>{ a=String(a||'').replace('+',''); b=String(b||'').replace('+',''); return !!a&&!!b&&(a.startsWith(b)||b.startsWith(a)); };
const belongs=(x,p)=>x.program===p.key&&(p.who!=='שלנו'||sameC(x.commit,pCommit(p)));   // commit numbers grow longer over time
const runKey=x=>ours(x)?x.program+'@'+String(x.commit||'').replace('+','').slice(0,7):x.program;
const progKey=p=>p.who==='שלנו'?p.key+'@'+pCommit(p).replace('+','').slice(0,7):p.key;
function drawProgs(){
 const rows=PROGS.map(p=>Object.assign({},p,{rk:progKey(p)})), known=new Set(rows.map(p=>p.rk));
 RUNS.forEach(x=>{ const k=runKey(x); if(!/^[0-9a-f]{7,}$/.test(x.program||'')) return;   // Yaron's runs only (this site is his)
   if(!rows.some(p=>!p.old&&belongs(x,p))&&!known.has(k)){ known.add(k);
   rows.push({key:x.program,rk:k,sha:x.commit||x.program,time:(x.when||'').slice(5,16).replace('-','/'),epoch:0,who:'',desc:x.label,old:true}); } });
 const sel=$('prog').value;
 $('selp').textContent=(()=>{ const p=rows.find(p=>p.key===sel); return p?('נבחרה: '+p.sha+' | '+p.time+' | '+p.who+' | '+p.desc):''; })();
 let h='';
 rows.forEach(p=>{
  const rr=RUNS.map((x,i)=>[x,i]).filter(([x])=>p.old?runKey(x)===p.rk&&!PROGS.some(q=>belongs(x,q)):belongs(x,p));
  const best=rr.length?Math.max(...rr.map(([x])=>held(x))):0, last=rr.length?rr[rr.length-1][0]:null;
  const canRun=!p.old;
  h+='<tr class="pr'+(p.key===sel&&canRun?' sel':'')+'" data-k="'+esc(p.rk)+'" onclick="pickProg(this.dataset.k)"><td class="num">'+(openP===p.rk?'▾ ':'▸ ')+esc(p.sha)+'</td><td class="num">'+esc(p.time)+'</td><td>'+esc(p.who)+'</td><td>'+esc(p.desc)+(p.old?' <span class="mixnote">(גרסה ישנה, להיסטוריה)</span>':'')+'</td>'+
     '<td class="num">'+rr.length+'</td><td class="num">'+(rr.length?best.toFixed(1)+'s':'')+'</td><td>'+(last?esc(last.result):'')+'</td></tr>';
  if(openP===p.rk){
   h+= rr.length?'<tr class="rh"><td></td><td>מתי</td><td>איך נגמר</td><td>החזיק</td><td colspan="3">קבצים</td></tr>'+rr.slice().reverse().map(([x,i])=>runRow(x,i)).join('')
              :'<tr class="rh"><td></td><td colspan="6">עוד לא הורצה</td></tr>';
  }
 });
 $('progs').innerHTML=h||'<tr><td colspan="7">אין תוכניות</td></tr>';
}
function viewTick(s){
 // same page as the PC, but nothing here touches the drone
 const pc=s.pc_age<5, ok=pc&&s.drone_age<2&&s.video_age<2, c=s.current, t=s.tele||{};
 $('fly').style.display='none'; $('prog').disabled=!!s.running;
 const sel=s.options.find(o=>c&&o[0]===c.program); if(s.running&&sel) $('prog').value=sel[0];
 $('status').textContent=!pc?'המחשב שמחובר לרחפן לא מחובר כרגע':(s.running?(s.loading?'טוען את הגרסה...':s.pre?'מצלם שנייה לפני ההמראה...':('בטיסה: '+Math.floor(s.elapsed)+' שניות')):(ok?'הרחפן מוכן (צפייה בלבד)':'אין קשר לרחפן'));
 $('status').style.color=!pc?'#f25757':(s.running?'#f0b429':(ok?'#3ccf5a':'#f25757'));
 if(pc&&s.connecting&&!s.running){ $('status').textContent=s.connecting; $('status').style.color='#f0b429'; }
 const lamp=(on,tx)=>'<span style="padding:6px 10px;border-radius:14px;font-size:13px;font-weight:600;background:'+(on?'#1f5f33':'#5a2626')+'">'+tx+(on?' ✓':' ✗')+'</span>';
 $('lamps').innerHTML=lamp(pc,'מחשב הרחפן')+lamp(ok,'רחפן');
 $('net').textContent='צפייה בלבד';
 $('cur').innerHTML=c?kv(Object.assign({'קומיט':c.commit,'מה רץ':c.label,'התחיל':c.when},s.running?{'רץ כבר':Math.floor(s.elapsed)+' שניות'}:(!s.running&&s.last?{'הריצה נגמרה אחרי':s.last.airtime+' שניות','איך נגמרה':s.last.result,'החזיק':s.last.held||'0'}:{}))):'<b>עוד לא הורצה טיסה</b><span></span>';
 if(s.running) drawMix(t.out_roll,t.out_pitch,t.out_thr,t.out_yaw); else drawMix();
 $('tele').innerHTML=Object.keys(t).length?kv({'זמן':t.t,'שלב':t.phase,'יש תמונה':t.ok==='1'?'כן':(t.ok==='0'?'לא':''),'הצידה (px)':t.x,'גובה (px)':t.y,'גודל':t.s,'נקודות':t.n,
    'סיבוב שנשלח':t.out_yaw,'גלגול שנשלח':t.out_roll,'עלרוד שנשלח':t.out_pitch,'גז שנשלח':t.out_thr}):'<b>יופיע בזמן הטיסה</b><span></span>';
 $('note').textContent='';
 const l=(s.log||[]).join('\\n'); if(mode!=='replay'&&l!==lastLog){lastLog=l;$('log').textContent=l;$('log').scrollTop=1e9;}
}
// ---- flowchart: the selected option, optionally next to another one; lines that differ are marked ----
const PH={takeoff:'המראה',hold:'החזקה',climb:'טיפוס',search:'חיפוש הייחוס',land:'נחיתה של הקוד',flight:'טיסה',wait_ref:'מחכה לייחוס',rise:'עלייה',lock:'נעילה'};
let flowA=null, flowB=null, flowWait=null, flowSel='';
async function getFlow(p){ if(!p) return null; try{ return await (await fetch(API+'/flow?p='+encodeURIComponent(p))).json(); }catch(e){ return null; } }
async function flowLoad(){ if(!$('flow')) return;
 clearTimeout(flowWait); const a=$('prog').value, b=$('cmp').value;
 const [ra,rb]=await Promise.all([getFlow(a),getFlow(b)]);
 flowA=ra&&ra.doc; flowB=rb&&rb.doc; drawFlow(ra,rb);
 if((ra&&!ra.doc&&!ra.error)||(b&&rb&&!rb.doc&&!rb.error)) flowWait=setTimeout(flowLoad,3000);
}
const GH='https://github.com/oricohen792/cave-drone-gz/commit/';
const shaOf=d=>String(d.commit||'').replace('+','');
function fieldMap(d,i){ const o={}; ((d&&d.logic[i]||{}).fields||[]).forEach(f=>o[f.k]=f); return o; }
function drawFlow(ra,rb){
 const A=ra&&ra.doc, B=$('cmp').value?(rb&&rb.doc):null, two=!!$('cmp').value;
 $('flowhead').textContent=A?('Logical card, read from the source code only (nothing is run): the 11 fixed building blocks, each with fixed fields recognized in the code, so different code that does the same thing shows the same. Hover a value to see the code it came from. '+(two?'Yellow = the two versions differ.':'')):'';
 if(!A){ $('flow').innerHTML='<div class="mixnote">'+(ra&&ra.error?'Could not read the code: '+esc(ra.error):'Loading...')+'</div>'; return; }
 if(two&&!B){ $('flow').innerHTML='<div class="mixnote">'+(rb&&rb.error?'Could not read the code: '+esc(rb.error):'Loading...')+'</div>'; return; }
 const head=d=>{ const sha=String(d.commit||'').replace('+',''); return '<a href="'+GH+sha+'" target="_blank">'+esc(sha)+'</a>'+(String(d.commit||'').includes('+')?' (+ uncommitted)':''); };
 let h='<table class="lt"><thead><tr><th style="width:20%">Field</th><th>'+head(A)+' <span class="mixnote">'+esc(A.label)+'</span></th>'+(two?'<th>'+head(B)+' <span class="mixnote">'+esc(B.label)+'</span></th>':'')+'</tr></thead><tbody>';
 A.logic.forEach((blk,i)=>{
  const fa=fieldMap(A,i), fb=two?fieldMap(B,i):{};
  const keys=[...new Set(Object.keys(fa).concat(Object.keys(fb)))];
  const ndiff=two?keys.filter(k=>String((fa[k]||{}).v)!==String((fb[k]||{}).v)).length:0;
  h+='<tr class="bh"><td colspan="'+(two?3:2)+'"><b>'+esc(blk.title)+'</b> <span class="mixnote">'+esc(blk.what)+'</span>'+(two?(ndiff?' <span class="dn">'+ndiff+' different</span>':' <span class="sm">same</span>'):'')+'</td></tr>';
  keys.forEach(k=>{
   const x=fa[k], y=fb[k], diff=two&&String((x||{}).v)!==String((y||{}).v);
   const cell=f=>'<td'+(diff?' class="chg"':'')+' title="'+esc(f&&f.ev||'')+'">'+esc(f?f.v:'—')+'</td>';
   h+='<tr><td class="fk">'+esc(k)+'</td>'+cell(x)+(two?cell(y):'')+'</tr>';
  });
 });
 $('flow').innerHTML=h+'</tbody></table>';
}
function flowOptions(opts){ if(!$('cmp')) return;
 const keep=$('cmp').value;
 $('cmp').innerHTML='<option value="">No comparison</option>'+opts.map(o=>'<option value="'+o[0]+'">'+esc(o[1])+'</option>').join('');
 $('cmp').value=keep; $('cmp').onchange=flowLoad;
}
let wasDown=false, lastVideoOk=true;
async function tick(){
 try{
  const s=await (await fetch((CTL||API)+'/state')).json();
  if($('camrate')){ const c=s.cam; $('camrate').textContent=c?('מצלמה: '+Math.round(c.fps)+' תמונות בשנייה ('+c.gap_ms+' ms)'):''; $('camrate').style.color=c&&c.fps<15?'#f25757':'#8fd19e'; }
  $('curlink').innerHTML=!DECMODE&&!s.running&&s.last&&s.last.id?'<a href="/?decisions#'+encodeURIComponent(s.last.id)+'" target="_blank">הסרטון, הלוג וההחלטות של הריצה הזו ↗</a>':'';
  const u=s.upload; $('upl').textContent=!u?'':u.retry?('⚠ ההעלאה לשרת נכשלה, מנסה שוב: '+u.left+' קבצים'):
    ('⬆ מעלה לשרת את הריצה '+(u.run||'').slice(9)+': עוד '+u.left+' קבצים'+(u.video_up?'':' — הסרטון עוד לא עלה')+(u.runs>1?' (ועוד '+(u.runs-1)+' ריצות בתור)':''));
  // the picture stream ends when the console restarts or the video drops: reopen it when it comes back
  const vok=s.video_age<2;
  if(wasDown||(vok&&!lastVideoOk)){ $('cam').src=(CTL||API)+'/stream?'+Date.now(); }
  wasDown=false; lastVideoOk=vok;
  if(JSON.stringify(s.programs)!==JSON.stringify(PROGS)){ PROGS=s.programs||[]; drawProgs(); }
  const opts=JSON.stringify(s.options); if(opts!==lastProgs){ lastProgs=opts; const keep=$('prog').value;
    $('prog').innerHTML=s.options.map(o=>'<option value="'+o[0]+'">'+esc(o[1])+'</option>').join(''); if(keep&&userPicked) $('prog').value=keep; else $('prog').selectedIndex=0; flowOptions(s.options); drawProgs(); }
  $('prog').onchange=()=>{ if(mode==='replay') live(); flowLoad(); };

  const ok=s.drone_age<2&&s.video_age<2, c=s.current;
  isRunning=s.running;
  if(s.running&&mode==='replay'&&!DECMODE) live();                   // a run started: back to the live picture
  if(mode==='replay'){ const v=$('rv'); const pz=v.paused&&!stepTimer; $('fly').style.display=''; $('fly').textContent=pz?'Play':'Stop'; $('fly').style.background=pz?'#2f6fed':'#b7791f'; $('fly').disabled=false; $('prog').disabled=false; runs(); setTimeout(tick,300); return; }
  if(VIEW){ viewTick(s); runs(); setTimeout(tick,300); return; }
  $('fly').style.display='';
  if(flyHold&&s.running!==flyWas&&Date.now()>flyHold-1300) flyHold=0;   // (but at least 0.7 s after the press)              // the server took the press: the button follows it again
  const held=Date.now()<flyHold;
  if(DECMODE) $('fly').style.display='none';
  if(!held){ $('fly').textContent=s.running?'עצור':'הרצה'; $('fly').style.background=s.running?'#b7791f':'#2fa84f'; }
  $('status').textContent=s.running?(s.loading?'טוען את הגרסה...':s.pre?'מצלם שנייה לפני ההמראה...':s.arming?'ARM: מפעיל מנועים...':('רץ: '+Math.floor(s.elapsed)+' שניות')):(ok?'מוכן להרצה':'אין קשר לרחפן (רשת: '+(s.ssid||'לא מחובר')+')');
  $('status').style.color=s.running?'#f0b429':(ok?'#3ccf5a':'#f25757');
  if(s.connecting&&!s.running){ $('status').textContent=s.connecting; $('status').style.color='#f0b429'; }
  $('fly').disabled=held||(!s.running&&!ok); $('prog').disabled=s.running;
  if($('m_go')) $('m_go').disabled=s.running||!ok;
  if($('calib')) $('calib').disabled=s.running||!ok;
  const onD=s.ssid===s.drone_ssid;
  $('w_drone').disabled=s.running||!!s.connecting;
  $('w_drone').textContent=s.connecting?'מתחבר...':(ok?'חבר מחדש לרחפן':'התחבר לרחפן');
  $('w_drone').title='מנתק את האתר של אורי (8766) אם צריך, עובר לרשת הרחפן ופותח קשר חדש';
  const lamp=(on,t)=>'<span style="padding:6px 10px;border-radius:14px;font-size:13px;font-weight:600;background:'+(on?'#1f5f33':'#5a2626')+'">'+t+(on?' ✓':' ✗')+'</span>';
  $('lamps').innerHTML=lamp(ok,'רחפן')+lamp(s.internet,'אינטרנט');
  $('net').textContent=onD?(ok?'':'מחכה לתשובה ולווידאו מהרחפן...'):'המחשב לא מחובר לרשת של הרחפן';
  $('cur').innerHTML=c?kv(Object.assign({'קומיט':c.commit,'מה רץ':c.label,'התחיל':c.when},s.running?{'רץ כבר':Math.floor(s.elapsed)+' שניות'}:(!s.running&&s.last?{'הריצה נגמרה אחרי':s.last.airtime+' שניות','איך נגמרה':s.last.result,'החזיק':s.last.held||'0'}:{}),{'תיקייה':(c.dir||'').split(/[\\\\/]/).pop()})):'<b>עוד לא הורצה טיסה מאז שהאתר עלה</b><span></span>';
  const t=s.tele||{};
  if(s.running) drawMix(t.out_roll,t.out_pitch,t.out_thr,t.out_yaw); else drawMix();
  $('tele').innerHTML=Object.keys(t).length?kv({'זמן':t.t,'שלב':t.phase,'יש תמונה':t.ok==='1'?'כן':(t.ok==='0'?'לא':''),'הצידה (px)':t.x,'גובה (px)':t.y,'גודל':t.s,'נקודות':t.n,
     'סיבוב שנשלח':t.out_yaw,'גלגול שנשלח':t.out_roll,'עלרוד שנשלח':t.out_pitch,'גז שנשלח':t.out_thr}):'<b>יופיע בזמן הטיסה</b><span></span>';
  $('note').textContent=[s.fetch_note,s.note].filter(Boolean).join(' | ');
  const l=s.log.join('\\n'); if(l!==lastLog){lastLog=l;$('log').textContent=l;$('log').scrollTop=1e9;}
  runs();
  drawCal(s.takeoff_calibration);
 }catch(e){$('status').textContent='השרת לא עונה'; wasDown=true;}
 setTimeout(tick,300);
}
window.addEventListener('load',()=>setTimeout(()=>{$('cam').src=(CTL||API)+'/stream';},50));
// ---- decisions mode (?decisions): every decision with its measured picture and its reference picture.
// Computed here from the flight's own black box (csv) and saved frames, so it works on the server page as well.
let DD=null, dcur=0;
// two screens (Ori 15/12): "/" runs the drone and nothing else; "/?decisions" has every run's video, log, black box and decisions
if(DECMODE){
 ['fly','stop','calib','w_drone','lamps','net','histlink'].forEach(i=>$(i)&&($(i).style.display='none'));
 document.querySelectorAll('.bar button.small').forEach(b=>b.style.display='none');
 ['progcard','prog','selp','upl','status','cur','curlink'].forEach(i=>$(i)&&($(i).style.display='none'));
 document.querySelectorAll('.page > .bar').forEach(b=>b.style.display='none');            // no run controls here at all
 document.querySelectorAll('h2').forEach(h=>{ if(h.textContent==='הריצה הנוכחית') h.style.display='none'; });
 const pg=document.querySelector('.page'); pg.insertBefore($('decpage'),pg.firstChild); $('decpage').style.display='block'; decInit();
} else {
 ['progcard','decview','histbits','rctl','decs','rref'].forEach(i=>$(i)&&($(i).style.display='none'));
 $('prog').style.display=''; Object.assign($('prog').style,{flex:'1 1 100%',width:'100%',maxWidth:'none',fontSize:'15px',padding:'6px'}); $('selp').style.display='none';   // full width, the whole line readable (Ori)
}
async function decInit(){                                // the runs screen: one table of every run, newest first (Ori)
 RUNS=await (await fetch(API+'/runs')).json(); lastRuns=JSON.stringify(RUNS);
 const r=RUNS.map((x,i)=>[x,i]).filter(([x])=>x.video||x.csv).reverse();
 $('runrows').innerHTML=r.map(([x,i])=>{ const L=String(x.label||'').split(' | '), sha=x.commit||x.program||L[0]||'', when=L[1]||'', desc=L.slice(L.length>3?3:2).join(' | ');
   return '<tr class="pr" id="run'+i+'" onclick="pickRun('+i+')"><td class="num">'+esc(String(x.when||'').slice(5,16))+'</td><td class="num">'+esc(x.airtime!==undefined?x.airtime+'s':'')+
     '</td><td>'+esc(x.result||'')+'</td><td class="num">'+esc(String(sha).slice(0,8))+'</td><td class="num">'+esc(when)+'</td><td>'+esc(desc)+'</td><td>'+(x.video?'▶':'')+'</td></tr>'; }).join('')||'<tr><td colspan="7">אין עדיין ריצות</td></tr>';
 const want=decodeURIComponent(location.hash.slice(1)), k=r.findIndex(([x])=>x.id===want);
 if(r.length) pickRun(r[k>=0?k:0][1], k>=0);
}
function pickRun(i,scroll=true){
 document.querySelectorAll('#runrows tr.sel').forEach(t=>t.classList.remove('sel')); const row=$('run'+i); if(row) row.classList.add('sel');
 const x=RUNS[i]||{}; $('runhead').textContent='ריצה '+String(x.when||'').slice(0,16)+'  ·  '+(x.commit||x.program||'')+'  ·  '+(x.result||'');
 openRun(i); if(scroll) setTimeout(()=>$('runhead').scrollIntoView({behavior:'smooth'}),300);
}
async function decLoad(x){
 const res=await fetch(API+'/media/'+x.csv);
 if(!res.ok){ DD=null; $('dsum').textContent='קבצי הריצה עוד עולים לשרת... (מנסה שוב)'; $('drows').innerHTML='';
   setTimeout(()=>{ if(rec===x||(DD===null&&$('decview').style.display!=='none')) decLoad(x); },5000); return; }
 const NL=String.fromCharCode(10), txt=await res.text();
 const lines=txt.split(NL).map(l=>l.trim()).filter(l=>l), head=lines[0].split(',');
 const rows=lines.slice(1).map(l=>{ const v=l.split(','), o={}; head.forEach((h,k)=>o[h]=v[k]); return o; });
 const day=x.csv.split('/')[0], files=x.dec_frames, ft=files.map(f=>parseFloat(f.split('_t')[1]));
 const near=t=>{ let b=0; for(let k=1;k<ft.length;k++) if(Math.abs(ft[k]-t)<Math.abs(ft[b]-t)) b=k; return files[b]; };
 // the picture files are numbered by frame (00063_t... = frame 63): a decision shows ITS frame_id, and when the code's
 // reference_id is itself a frame number (newer versions), the reference shown is that very frame (Yaron 15/12: the
 // page showed the wrong reference at the loss). Older versions number references 1, 2, 3...: first valid use, as before.
 const byNum={}; files.forEach(f=>{ byNum[parseInt(f,10)]=f; });
 const fids=new Set(rows.map(z=>z.frame_id)), rids=[...new Set(rows.map(z=>z.reference_id).filter(r=>r!==undefined&&r!==''))];
 const refIsFrame=rids.length>3&&rids.filter(r=>fids.has(r)).length>=rids.length/2;
 const refs={};
 rows.forEach(z=>{ z.cap=(parseFloat(z.t)||0)-(parseFloat(z.measurement_age_ms)||0)/1000; z.frame=byNum[parseInt(z.frame_id,10)]||near(z.cap);
   if(refIsFrame&&byNum[parseInt(z.reference_id,10)]) refs[z.reference_id]=byNum[parseInt(z.reference_id,10)];
   else if(!(z.reference_id in refs) && (z.measurement_valid==='1'||z.measurement_valid==='True')) refs[z.reference_id]=z.frame; });
 DD={id:x.id,rows,refs,img:f=>API+'/media/'+day+'/'+x.id+'-frame-'+f}; dcur=0; decDraw(); trajCalc(); decShow(0,false);
}
// Yaron 15/12 14:38: how long since the last absolute / usable picture (his code lands at 1000 ms without absolute)
const msCell=v=>{ if(v===undefined||v==='') return '<td></td>'; const n=+v; return '<td'+(n>=700?' class="bad"':n>=300?' style="color:#f0b429"':'')+'>'+(isNaN(n)?esc(v):Math.round(n))+'</td>'; };
// in the air or on the floor (Ori 15/12): the code's own liftoff_confirmed; older versions without it: arming/post_arm = floor
const airOf=z=>{ if(z.liftoff_confirmed!==undefined&&z.liftoff_confirmed!=='') return z.liftoff_confirmed==='1'||z.liftoff_confirmed==='True';
  if(['arming','post_arm'].includes(z.phase)) return false; return null; };
// each decision in words (Ori 15/12): pitch negative = back, roll positive = right, throttle + = up, yaw + = turn right
function inWords(z){
 if(['arming','post_arm'].includes(z.phase)) return 'arming motors';
 const amt=v=>{ const a=Math.abs(v); return a>=50?'strong ':a<20?'slight ':''; };
 const part=(v,pos,neg)=>{ v=+v; if(isNaN(v)||Math.abs(v)<5) return ''; return amt(v)+(v>0?pos:neg); };
 const w=[part(z.pitch,'forward','back'),part(z.roll,'right','left'),part(z.thr,'up','down'),part(z.yaw,'turn right','turn left')].filter(Boolean);
 return w.length?w.join(' + '):'hold';
}
function decDraw(){ let prev=null;
 $('drows').innerHTML=DD.rows.map((z,k)=>{ const nr=prev!==null&&z.reference_id!==prev; prev=z.reference_id; const age=+z.measurement_age_ms, pr=+z.processing_duration_ms;
  const air=airOf(z);
  return '<tr data-k="'+k+'" onclick="decShow('+k+')"'+(air===true?' class="air"':air===false?' class="ground"':'')+'><td>'+k+'</td><td>'+esc(z.t)+'</td><td>'+esc(z.frame_id)+'</td><td'+(age>300?' class="bad"':'')+'>'+Math.round(age)+'</td>'
   +'<td'+(pr>100?' class="bad"':'')+'>'+(isNaN(pr)?'':Math.round(pr))+'</td><td'+(nr?' class="newref"':'')+'>'+esc(z.reference_id)+'</td><td>'+esc(z.reason_for_reference_change)+'</td>'
   +'<td'+(z.tracking_state!=='TRACKING'?' class="bad"':'')+'>'+esc(z.tracking_state)+'</td><td'+(z.measurement_valid!=='1'?' class="bad"':'')+'>'+esc(z.measurement_valid)+'</td>'
   +'<td>'+esc(z.match_method)+'</td><td>'+esc(z.inlier_count)+'</td><td>'+esc(z.x)+'</td><td>'+esc(z.y)+'</td><td>'+esc(z.s)+'</td><td>'+esc(z.roll)+'</td><td>'+esc(z.pitch)+'</td><td>'+esc(z.thr)+'</td>'+(z.yaw!==undefined&&z.yaw!==''?'<td>'+esc(z.yaw)+'</td>':'<td style="color:#8b93a3" title="fixed by the code: yaw=128 (center), not a decision">0*</td>')+'<td>'+esc(z.phase)+'</td>'
   +'<td>'+esc(z.pose_mode||'')+'</td>'+msCell(z.time_since_absolute_ms)+msCell(z.time_since_usable_visual_ms)+'<td style="white-space:nowrap">'+esc(inWords(z))+'</td></tr>'; }).join('');
 const ages=DD.rows.map(z=>+z.measurement_age_ms).filter(v=>!isNaN(v)).sort((a,b)=>a-b);
 $('dsum').textContent=(DD.rows.length&&DD.rows[0].yaw===undefined?'*yaw = 0 קבוע: הקוד שולח תמיד 128 (מרכז, בלי סיבוב), זו לא החלטה | ':'')+DD.rows.length+' החלטות | גיל תמונה חציוני '+Math.round(ages[Math.floor(ages.length/2)]||0)+' ms | '+Object.keys(DD.refs).length+' תמונות ייחוס';
}
function decArrow(){
 // the code's own x / y for this decision: shift of the picture center vs the origin, in pixels of its 320x240 frame.
 // Red arrow from the center at true size (pixels of the frame); grey when the measurement was invalid (old values kept).
 const im=$('dfimg'), c=$('dfarr'); if(!DD||!im.clientWidth) return; const z=DD.rows[dcur];
 const W=im.clientWidth, H=im.clientHeight; c.width=W; c.height=H; const g=c.getContext('2d'); g.clearRect(0,0,W,H);
 if(z.x===undefined||z.x==='') return;
 const k=W/320, x=+z.x, y=+z.y, sc=+z.s||1, cx=W/2, cy=H/2, ex=cx+x*k, ey=cy+y*k, ok=z.measurement_valid==='1';
 const col=ok?'#ff4d4d':'#9aa3b2';
 g.strokeStyle='rgba(255,255,255,0.7)'; g.lineWidth=1; g.beginPath(); g.moveTo(cx-8,cy); g.lineTo(cx+8,cy); g.moveTo(cx,cy-8); g.lineTo(cx,cy+8); g.stroke();
 g.strokeStyle=col; g.fillStyle=col; g.lineWidth=3; g.beginPath(); g.moveTo(cx,cy); g.lineTo(ex,ey); g.stroke();
 const a=Math.atan2(ey-cy,ex-cx), L=Math.hypot(ex-cx,ey-cy); if(L>6){ g.beginPath(); g.moveTo(ex,ey); g.lineTo(ex-12*Math.cos(a-0.4),ey-12*Math.sin(a-0.4)); g.lineTo(ex-12*Math.cos(a+0.4),ey-12*Math.sin(a+0.4)); g.closePath(); g.fill(); }
 g.strokeStyle='#3fb6ff'; g.lineWidth=2; g.beginPath(); g.arc(cx,cy,Math.max(4,40*k*sc/ (sc>0?1:1)),0,7); g.stroke();
 g.font='bold 14px Consolas,monospace'; g.fillStyle='#000'; g.fillRect(6,6,190,22); g.fillStyle=col;
 g.fillText('x '+x.toFixed(1)+'  y '+y.toFixed(1)+'  s '+sc.toFixed(3)+(ok?'':'  (old)'),10,22);
}
// ---- theoretical path (Ori 15/12): what the drone would do if it flew exactly the commands, with real physics ----
// assumptions (estimates, the drone reports none of them): full stick 127 = 25 deg tilt reached with a 0.15 s lag;
// horizontal acceleration g*tan(tilt) minus drag 1.0/s; throttle stick = climb rate, full = 1.0 m/s with a 0.3 s lag;
// start 1.5 m from the wall; camera focal ~277 px (320 px wide, ~60 deg). pitch - = back, roll + = right.
const TR={tilt:25, tauTilt:0, drag:0.5, vz:1.0, tauZ:0, d0:1.5, f:277, g:9.81};   // a perfect drone in a closed lab (Ori): no lag, no wind
function trajCalc(){
 const R=DD.rows, t0i=R.findIndex(z=>!['arming','post_arm'].includes(z.phase)); DD.traj=null; if(t0i<0) return;
 let th=0, ph=0, vx=0, vf=0, vz=0, x=0, fw=0, h=0, tp=parseFloat(R[t0i].t); const out=[];
 R.forEach((z,k)=>{ const t=parseFloat(z.t); if(k<t0i){ out.push(null); return; }
  const dt=Math.max(0,Math.min(0.1,t-tp)); tp=t;
  const rT=(+z.roll||0)/127*TR.tilt, pT=(+z.pitch||0)/127*TR.tilt;
  const kT=TR.tauTilt>0?Math.min(1,dt/TR.tauTilt):1; th+=(rT-th)*kT; ph+=(pT-ph)*kT;
  vx+=(TR.g*Math.tan(th*Math.PI/180)-TR.drag*vx)*dt; vf+=(TR.g*Math.tan(ph*Math.PI/180)-TR.drag*vf)*dt;   // pitch + = forward = toward the wall
  vz+=(((+z.thr||0)/127*TR.vz)-vz)*(TR.tauZ>0?Math.min(1,dt/TR.tauZ):1);
  x+=vx*dt; fw+=vf*dt; h=Math.max(0,h+vz*dt);
  // measured, only absolute (relative to the starting picture): scale -> distance, px -> meters at that distance
  let m=null; const s=parseFloat(z.s), mx=parseFloat(z.x), my=parseFloat(z.y);
  if(z.pose_mode==='ABSOLUTE'&&(z.measurement_valid==='1'||z.measurement_valid==='True')&&s>0.3&&s<3){ const D=TR.d0/s; m={x:-mx*D/TR.f, fw:TR.d0-D, h:my*D/TR.f}; }
  out.push({t, x, fw, h, m}); });
 DD.traj=out;
 const last=out.filter(Boolean).pop();
 $('trajnote').textContent='רחפן מושלם: מבצע כל פקודה מיד (בלי השהיה), בלי רוח וסחיפה. פיזיקה: הטיה → תאוצה g·tan, גרר אוויר '+TR.drag+'/s. הנחות: מקל מלא = הטיה של '+TR.tilt+'°, גז מלא = '+TR.vz+' m/s עלייה, התחלה '+TR.d0+' m מהקיר. בסוף אצל הרחפן המושלם: '+(last?('ימינה '+last.x.toFixed(2)+' m, לכיוון הקיר '+last.fw.toFixed(2)+' m, גובה '+last.h.toFixed(2)+' m'):'');
}
function trajDraw(){
 const c=$('trajc'); if(!c||!DD||!DD.traj) return; const W=c.clientWidth, H=c.clientHeight; c.width=W; c.height=H; const g=c.getContext('2d');
 const P=DD.traj.filter(Boolean); if(P.length<2) return; const tA=P[0].t, tB=P[P.length-1].t;
 const panels=[['x','ימינה (+) / שמאלה (-) m'],['fw','לכיוון הקיר (+) / ממנו (-) m'],['h','גובה m']], ph=H/3, L=46;
 const tx=t=>L+(t-tA)/(tB-tA||1)*(W-L-8);
 panels.forEach(([k,label],i)=>{ const y0=i*ph, vals=P.map(p=>p[k]).concat(P.filter(p=>p.m).map(p=>p.m[k]));
  let lo=Math.min(0,...vals), hi=Math.max(0.05,...vals); const pad=(hi-lo)*0.1||0.05; lo-=pad; hi+=pad;
  const ty=v=>y0+6+(1-(v-lo)/(hi-lo))*(ph-14);
  g.strokeStyle='#2a3140'; g.strokeRect(L,y0+4,W-L-8,ph-10); g.fillStyle='#8b93a3'; g.font='11px sans-serif'; g.textAlign='right';
  g.fillText(hi.toFixed(2),L-3,y0+14); g.fillText(lo.toFixed(2),L-3,y0+ph-8); g.textAlign='left'; g.fillText(label,L+6,y0+16);
  g.strokeStyle='#39414f'; g.beginPath(); g.moveTo(L,ty(0)); g.lineTo(W-8,ty(0)); g.stroke();
  g.strokeStyle='#4ea1ff'; g.lineWidth=2; g.beginPath(); P.forEach((p,j)=>{ j?g.lineTo(tx(p.t),ty(p[k])):g.moveTo(tx(p.t),ty(p[k])); }); g.stroke(); g.lineWidth=1;
  g.fillStyle='#f0b429'; P.forEach(p=>{ if(p.m){ g.beginPath(); g.arc(tx(p.t),ty(p.m[k]),2,0,7); g.fill(); } }); });
 const cur=DD.traj[dcur]; if(cur){ g.strokeStyle='#ffffff'; g.beginPath(); g.moveTo(tx(cur.t),0); g.lineTo(tx(cur.t),H); g.stroke(); }
}
function decShow(k,jump=true){ if(!DD||!DD.rows.length) return; dcur=Math.max(0,Math.min(DD.rows.length-1,k)); const z=DD.rows[dcur]; trajDraw();
 document.querySelectorAll('#drows tr').forEach(tr=>tr.classList.toggle('sel',+tr.dataset.k===dcur));
 const tr=document.querySelector('#drows tr[data-k="'+dcur+'"]'); if(tr) tr.scrollIntoView({block:'nearest'});
 $('dfimg').src=DD.img(z.frame); decArrow();
 $('dfinfo').textContent='decision #'+dcur+' at t='+z.t+'s | frame '+z.frame_id+' taken at '+z.cap.toFixed(2)+'s ('+Math.round(+z.measurement_age_ms)+' ms old) | '+z.tracking_state+(z.measurement_valid==='1'?'':' INVALID')+' | '+(z.match_method||'')+' '+(z.inlier_count||'')+' pts | ref '+(z.reference_id||'?')+(z.local_reference_id&&z.local_reference_id!=='-1'?' (local ref '+z.local_reference_id+')':'');
 const rf=DD.refs[z.reference_id]; $('drimg').src=rf?DD.img(rf):'';
 if(!DECMODE&&mode==='replay'&&DD.id===(rec&&rec.id)&&jump){ const v=$('rv'); stopSteps(); v.pause(); v.currentTime=Math.max(0,parseFloat(z.t)||0); }
 $('drinfo').textContent='reference '+z.reference_id+' | '+(z.reason_for_reference_change||'')+' | ref age '+(z.reference_age_ms||'')+' ms'+(rf?'':' (no valid picture for it)');
}
document.addEventListener('keydown',e=>{ if(!DECMODE&&$('decview').style.display==='none') return; if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)) return; if(e.key==='ArrowDown'){e.preventDefault();decShow(dcur+1);} else if(e.key==='ArrowUp'){e.preventDefault();decShow(dcur-1);} });
tick();
</script></body></html>"""




def state_dict():
    cur = S["current"]
    return dict(S, options=options(), programs=programs(),
                elapsed=time.time() - cur["started"] if (S["running"] and cur) else 0,
                drone_ssid=SSID, home_ssid=HOME_SSID,
                drone_age=time.time() - drone.last_reply if drone.last_reply else 99,
                video_age=time.time() - video_t[0] if video_t[0] else 99,
                takeoff_calibration=calibration_public_state())


# ---- relay: the same page on the server, view only (only this PC, on the drone's WiFi, can fly) ----
RELAY_HOST = os.environ.get("UFO_RELAY_HOST", "ufo.16-76-185-174.sslip.io")
RELAY_TOKEN_FILE = os.path.join(HERE, ".secrets", "relay_token")


class Relay:
    """One kept-alive HTTPS connection per thread; any error just reconnects on the next call."""
    def __init__(self, token):
        self.token, self.c = token, None

    def req(self, method, path, data=b"", ctype="application/octet-stream", timeout=6):
        import http.client
        for attempt in (0, 1):
            try:
                if self.c is None:
                    self.c = http.client.HTTPSConnection(RELAY_HOST, timeout=timeout)
                self.c.request(method, path, body=data or None, headers={"X-Token": self.token, "Content-Type": ctype})
                r = self.c.getresponse(); b = r.read()
                if r.status != 200:
                    raise OSError(f"relay {path}: HTTP {r.status}")
                return b
            except Exception:
                try:
                    self.c.close()
                except Exception:
                    pass
                self.c = None
                if attempt:
                    raise


def relay_state(token):
    R, page_sent, last_runs, last_flows = Relay(token), False, None, [None]
    while True:
        try:
            if not page_sent:
                R.req("POST", "/push/page", PAGE.encode("utf-8"), "text/html; charset=utf-8"); page_sent = True
            runs = load_runs(); rj = json.dumps(runs, ensure_ascii=False)
            d = {"state": state_dict()}
            if rj != last_runs:
                d["runs"] = runs
            flows = {}                                      # logical cards removed from the page
            fj = json.dumps(flows, ensure_ascii=False)
            if fj != last_flows[0]:
                d["flows"] = flows; last_flows[0] = fj
            R.req("POST", "/push/state", json.dumps(d, ensure_ascii=False).encode("utf-8"), "application/json")
            last_runs = rj; S["relay"] = time.time()
            time.sleep(0.4)
        except Exception:
            page_sent = False; last_runs = None; last_flows[0] = None; time.sleep(3)


def relay_frames(token):
    R, prev = Relay(token), None
    while True:
        try:
            fr = video.frame
            if fr is None or fr is prev:
                time.sleep(0.03); continue
            prev = fr
            ok, buf = cv2.imencode(".jpg", cv2.resize(fr, (480, 360)), [cv2.IMWRITE_JPEG_QUALITY, 60])
            if ok:
                R.req("POST", "/push/frame", buf.tobytes(), "image/jpeg", timeout=4)
            time.sleep(0.1)                                 # ~6-8 frames a second is plenty for watching
        except Exception:
            time.sleep(2)


def relay_media(token):
    """Upload the flight files the server does not have: newest flight first, its video first. One file that fails
    (e.g. a type the server does not accept yet) is skipped, it never stops the others."""
    from urllib.parse import quote
    R, failed = Relay(token), {}
    while True:
        try:
            have = set(json.loads(R.req("GET", "/push/have")))
            todo = []                                    # (run id, rel, local file) the server does not have yet
            today = time.strftime("%Y%m%d")              # only today's runs go up (Ori 15/12: the server keeps today's only)
            for r in reversed([x for x in load_runs() if str(x.get("id", "")).startswith(today)]):
                # the run's log.json also as <log>.json.csv: the server's file filter predates .json (the page tries both)
                # small files first (black box, references, decision frames, log), the videos last (Ori 15/12 10:12:
                # the page showed 0 decisions while the video was still going up)
                for rel in [r.get(k) for k in ("csv", "reference", "reply_csv") if r.get(k)] + [f for _, f in (r.get("refs") or [])] + \
                           [f"{r['id'][:8]}/{r['id']}-frame-{fn}" for fn in (r.get("dec_frames") or [])] + \
                           ([r["log"] + ".csv"] if r.get("log") else []) + \
                           [r.get(k) for k in ("video",) if r.get(k)]:   # flow_video: the page does not use it (10:21 15/12, the server went down mid-backlog)
                    f = os.path.join(HERE, "results", *(rel[:-4] if rel.endswith(".json.csv") else rel).split("/"))
                    if rel in have or rel.endswith(".json") and failed.get(rel) or not os.path.isfile(f):
                        continue
                    todo.append((r.get("id", ""), rel, f, r.get("video")))
            for i, (rid, rel, f, video) in enumerate(todo):
                left = [t for t in todo[i:] if t[0] == rid]
                # what the page shows: which run is going up, how many files are left, is its video up yet (Ori 15/12)
                S["upload"] = dict(run=rid, left=len(left), video_up=not any(t[1] == video for t in left),
                                   runs=len({t[0] for t in todo[i:]}), file=os.path.basename(rel))
                if failed.get(rel, 0) > time.time():
                    continue
                try:
                    R.req("POST", "/push/media?f=" + quote(rel), open(f, "rb").read(), timeout=120)
                    have.add(rel)
                except Exception:
                    failed[rel] = time.time() + (600 if rel.endswith(".json") else 30)   # .json: the server refuses it for now
            S["upload"] = None if not any(failed.get(t[1], 0) > time.time() and not t[1].endswith(".json") for t in todo) else \
                dict(run=todo[-1][0], left=sum(failed.get(t[1], 0) > time.time() and not t[1].endswith(".json") for t in todo), video_up=False, runs=0,
                     file="", retry=True)
        except Exception:
            pass
        time.sleep(15)


def start_relay():
    if not os.path.isfile(RELAY_TOKEN_FILE):
        print("relay: no .secrets/relay_token, the server page will not update"); return
    token = open(RELAY_TOKEN_FILE).read().strip()
    for target in (relay_state, relay_frames, relay_media):
        threading.Thread(target=target, args=(token,), daemon=True).start()
    print(f"relay: https://{RELAY_HOST}/ (view only)")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _cors(self):
        # the server page (view only) asks "is the console running on this PC?"; if yes it opens the console here
        self.send_header("Access-Control-Allow-Origin", "https://" + RELAY_HOST)
        self.send_header("Access-Control-Allow-Private-Network", "true")

    def do_OPTIONS(self):
        self.send_response(204); self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST"); self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Content-Length", "0"); self.end_headers()

    def _send(self, code, body=b"", ctype="application/json"):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store"); self._cors()
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0] == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/ping":
            self._send(200, b'{"console":true}')
        elif self.path == "/state":
            self._send(200, json.dumps(state_dict()).encode())
        elif self.path == "/decisions":
            self.send_response(302); self.send_header("Location", "/?decisions"); self.send_header("Content-Length", "0"); self.end_headers()
        elif self.path == "/dec/runs":
            import decisions
            self._send(200, json.dumps(decisions.runs(load_runs), ensure_ascii=False).encode("utf-8"))
        elif self.path.startswith("/dec/data?id="):
            import decisions
            from urllib.parse import unquote
            rid = unquote(self.path.split("=", 1)[1])
            run = next((r for r in decisions.runs(load_runs) if r["id"] == rid), None)
            if not run:
                self.send_error(404); return
            self._send(200, json.dumps(decisions.data(run), ensure_ascii=False).encode("utf-8"))
        elif self.path.startswith("/frames/"):
            import re as _re
            rel = self.path[len("/frames/"):].split("?")[0]
            if not _re.fullmatch(r"\d{8}/[\w.-]+-frames/\d{5}_t[\d.]+\.jpg", rel):
                self.send_error(404); return
            f = os.path.join(HERE, "results", *rel.split("/"))
            if not os.path.isfile(f):
                self.send_error(404); return
            self._send(200, open(f, "rb").read(), "image/jpeg")
        elif self.path == "/runs":
            self._send(200, json.dumps(load_runs()).encode())
        elif self.path.startswith("/flow?p="):
            from urllib.parse import unquote
            prog = unquote(self.path.split("=", 1)[1])
            doc = flow_doc(prog)
            self._send(200, json.dumps(dict(doc=doc, building=False, queued=False, error=None if doc else (flow_err.get(prog) or "no flowchart"),
                                            flying=False), ensure_ascii=False).encode("utf-8"))
        elif self.path.startswith("/media/"):
            rel = self.path[len("/media/"):].split("?")[0]
            allowed = {r.get(k) for r in load_runs() for k in ("video", "flow_video", "csv", "reference", "log", "calibration")} | \
                {f for r in load_runs() for _, f in (r.get("refs") or [])} | \
                {f"{r['id'][:8]}/{r['id']}-frame-{fn}" for r in load_runs() for fn in (r.get("dec_frames") or [])}
            path = os.path.join(HERE, "results", *rel.split("/"))
            if rel not in allowed or not os.path.isfile(path):
                self.send_error(404); return
            ctype = {"mp4": "video/mp4", "csv": "text/plain; charset=utf-8", "jpg": "image/jpeg", "json": "application/json; charset=utf-8"}.get(rel.rsplit(".", 1)[-1], "application/octet-stream")
            data = open(path, "rb").read()
            import re as _re
            m = _re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if m:                                        # seeking in the replay video needs byte ranges
                a = int(m.group(1)) if m.group(1) else 0
                z = min(int(m.group(2)), len(data) - 1) if m.group(2) else len(data) - 1
                part = data[a:z + 1]
                self.send_response(206); self.send_header("Content-Type", ctype); self._cors()
                self.send_header("Content-Range", f"bytes {a}-{z}/{len(data)}"); self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(part))); self.end_headers(); self.wfile.write(part)
                return
            self.send_response(200); self.send_header("Content-Type", ctype); self._cors(); self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        elif self.path == "/calibration":
            self._send(200, json.dumps(calibration_public_state(), ensure_ascii=False).encode("utf-8"))
        elif self.path.split("?")[0] == "/stream":
            self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
            prev = None
            CAM["viewers"] += 1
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
            finally:
                CAM["viewers"] -= 1
        else:
            self.send_error(404)

    def do_POST(self):
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError:
            d = {}
        if self.path == "/key":
            log(f"מקש מהדף: {d.get('k')} (מ-{self.client_address[0]}, דפדפן: {self.headers.get('User-Agent', '')[:40]})")
            if d.get("k") == "stop":
                keys.q.append(b" ")
                drone.emergency()                        # motors off now, whatever the program does with the key
                log("נלחץ: כבה מנועים")
            elif not S["running"]:                       # nothing runs: a LAND must not wait in the queue for the next run
                log("נלחץ: עצור, אבל אין ריצה (כבר נגמרה)")
                self._send(200, b'{"ok":true,"running":false}'); return
            else:
                keys.q.append(b"l"); log("נלחץ: עצור (נחיתה וסיום הריצה)")
        elif self.path == "/fly":
            ready = drone.last_reply and time.time() - drone.last_reply < 2 and video_t[0] and time.time() - video_t[0] < 2
            prog = str(d.get("program", ""))
            valid = (prog in OURS and not YARON_ONLY) or any(c["sha"] == prog for c in S["commits"])
            with fly_lock:                               # one run at a time: a double click must not start two
                if S["running"] or not ready or not valid:
                    self._send(409, b'{"ok":false}'); return
                S["running"] = True
            threading.Thread(target=run_flight_safe, args=(prog, d.get("params")), daemon=True).start()
        elif self.path == "/calibrate":
            # the drone's own level calibration: flag 80 for 2 s, only on the ground with the motors off
            with fly_lock:
                ok = drone.last_reply and time.time() - drone.last_reply < 2 and not S["running"] and not drone.active
                if not ok:
                    log("כיול נדחה: " + ("יש הרצה" if S["running"] else "המנועים פועלים" if drone.active else "אין קשר לרחפן"))
                    self._send(409, b'{"ok":false}'); return
                drone.press(ufo_fly.CALIB, 2.0)
                S["note"] = "מכייל: לא להזיז את הרחפן 3 שניות"
                log("כיול: דגל 80 לשתי שניות (על הרצפה, מנועים כבויים)")
        elif self.path == "/refresh":
            threading.Thread(target=refresh_commits, daemon=True).start()
        elif self.path == "/wifi":
            if not S["running"] and not S["connecting"]:
                threading.Thread(target=connect_drone, daemon=True).start()
        elif self.path == "/calibration":
            try:
                from takeoff_calibration import TakeoffCalibration, PhysicalOutcome, resolve_calibration_store
                cal = TakeoffCalibration(path=resolve_calibration_store(HERE), workspace=HERE)
                action = str(d.get("action") or "")
                if action == "reset":
                    if not d.get("confirm"):
                        self._send(400, b'{"ok":false,"error":"confirm required"}'); return
                    cal.reset(); log("takeoff calibration reset to +20")
                elif action == "new_session":
                    cal.new_session(battery_or_session_id=(d.get("battery") or None) or None)
                    log("takeoff calibration new session")
                elif action == "label":
                    tid = str(d.get("trial_id") or "")
                    phys = PhysicalOutcome(str(d.get("physical") or "UNKNOWN"))
                    prev = next((x for x in cal.trials if x.trial_id == tid), None)
                    labeled = cal.set_operator_outcome(tid, phys)
                    if prev is not None:
                        audit = f"label {prev.operator_physical_outcome}->{phys.value} @ {time.strftime('%Y-%m-%d %H:%M:%S')}"
                        labeled.notes = ((labeled.notes or "") + "; " + audit).strip("; ")
                        cal.save()
                    pend = S.get("pending_calibration") or {}
                    if pend.get("trial_id") == tid:
                        pend = dict(pend, physical_outcome=phys.value, operator_physical_outcome=phys.value)
                        S["pending_calibration"] = pend
                    try:
                        cpath = pend.get("calibration_path")
                        if cpath and os.path.isfile(cpath):
                            meta = json.load(open(cpath, encoding="utf-8"))
                            meta["physical_outcome"] = phys.value
                            meta["operator_physical_outcome"] = phys.value
                            meta["eligibility"] = labeled.eligibility
                            meta["exclusion_reason"] = labeled.exclusion_reason
                            meta["search_after_labeling"] = cal.recommendation()
                            meta["next_suggested_probe"] = cal.recommendation().get("next_probe")
                            meta["recommended_throttle"] = cal.recommendation().get("recommended_offset")
                            open(cpath, "w", encoding="utf-8").write(json.dumps(meta, ensure_ascii=False, indent=2))
                    except Exception as e:
                        log("calibration.json update failed: " + repr(e)[:120])
                    log(f"takeoff calibration label {tid[:8]} -> {phys.value}")
                else:
                    self._send(400, b'{"ok":false,"error":"unknown action"}'); return
                self._send(200, json.dumps(calibration_public_state(), ensure_ascii=False).encode("utf-8")); return
            except Exception as e:
                self._send(400, json.dumps({"ok": False, "error": str(e)}).encode()); return
        else:
            self.send_error(404); return
        self._send(200, b'{"ok":true}')


def watch():
    prev = None
    while True:
        fr = video.frame
        if fr is not None and fr is not prev:
            prev, video_t[0] = fr, time.time()
        if time.time() - ssid_t[0] > 3:
            ssid_t[0] = time.time(); S["ssid"] = wifi_now()
            # internet is a separate thing from the WiFi: with the iPhone on the cable the PC is on the drone's
            # WiFi AND online at the same time
            S["internet"] = "TTL=" in sh("ping -n 1 -w 700 1.1.1.1", timeout=5)[1]
        time.sleep(0.1)


if __name__ == "__main__":
    drone, video = ufo_fly.Drone(), ufo_fly.Video()
    refresh_ours()                                        # our commit numbers are local: show them from the start
    for target in (watch, telemetry, refresh_commits, auto_refresh, cam_watch):
        threading.Thread(target=target, daemon=True).start()
    start_relay()
    print(f"flight console: http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
