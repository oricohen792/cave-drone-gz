"""Local flight console: a wrapper around flight logics.  http://localhost:8765     python console.py

The console owns the link to the drone (stick packets + video) and only wraps the logic: pick a run option in the
combo, fly it, watch the live video with the choices of this run and the black-box values as they are written,
and on landing the run is packed into the flight log at the bottom (version, result, video, CSV, reference).

Run options (the combo):
  cal    takeoff_calibration.py  supervised takeoff-throttle probe (default; no HOLD/stabilization)
  ref    ref_hover.py  one fixed reference picture from liftoff, sideways error on the yaw stick   (ours)
  orb    rise10.py     picture locked in the air 2 s after takeoff, ORB + anchor frames           (ours)
  <sha>  wall_hover.py at that commit of origin/wall-hover-pd-trim (Yaron), newest first

Around a commit's logic, without touching it: wall_hover.py is written to _yaron_<sha>.py and imported from
there; companion modules from the same commit (e.g. wall_hover_vision.py) are loaded into sys.modules first so
imports work. Its git push is switched off (the console shares the run after landing), every black-box row is
flushed so the page can show it live, and the landing keeps the lean-back. STOP (or the space bar on the page)
cuts the motors. The flight log is flights/console_runs.json; a copy goes to results/<day>/runs.json in the repo.
"""
import importlib.util, inspect, json, os, shutil, subprocess, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

import rise10, ref_hover
import ufo_fly

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PORT, BRANCH = 8765, "origin/wall-hover-pd-trim"
SHOW_COMMITS = 2
SSID, HOME_SSID = "WIFI-UFO-b08741", "Ori"
RUNS = os.path.join(HERE, "flights", "console_runs.json")
FF = r"C:\Users\User\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe"
# Takeoff calibration is opt-in until P0/P1 runner guards are flight-proven.
OURS = {
    "ref": "שלנו: ייחוס קבוע (של אורי) + תיקון סיבוב | המראה של הרחפן",
    "refa": "שלנו: ייחוס קבוע (של אורי) + תיקון סיבוב | הקוד עושה ARM וממריא בגז",
    "orb": "שלנו: נעילה באוויר, ORB (rise10)",
    "cal": "שלנו: כיול גז המראה (ייעוץ, opt-in) | ARM + probe, בלי ייצוב/HOLD",
}
DEFAULT_PROGRAM = "ref"
REF_FILES = {"ref": "reference_wall.png", "refy": "reference_yaron.png", "refa": "reference_wall.png", "refya": "reference_yaron.png"}
REF_TAKEOFF = {"refa": "arm", "refya": "arm"}

drone = video = None
S = dict(running=False, pre=False, arming=False, current=None, tele={}, log=[], ssid="", commits=[], fetch_note="", note="", internet=False)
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
    sh("netsh wlan disconnect")
    for attempt in range(8):
        time.sleep(3 if attempt == 0 else 4)
        code, out = sh(f'netsh wlan connect name="{name}" ssid="{name}"')
        for _ in range(6):
            if wifi_now() == name:
                S["ssid"] = name; log("מחובר לרשת " + name); return True
            time.sleep(1)
    log("לא הצלחתי להתחבר לרשת " + name + ": " + out.strip()[:120])
    return False


def refresh_commits(fetch=True):
    if fetch:
        code, _ = sh(["git", "fetch", "-q", "origin"], cwd=REPO, timeout=25)
        S["fetch_note"] = "" if code == 0 else "לא הצלחתי למשוך מ-GitHub (אין אינטרנט?). מוצגים הקומיטים שכבר במחשב."
    # only the newest few of Yaron's versions in the combo (older commits stay in git and in the flight log)
    code, out = sh(["git", "log", BRANCH, "-" + str(SHOW_COMMITS), "--format=%h|%ad|%an|%s", "--date=format:%d/%m %H:%M", "--", "real/ufo/wall_hover.py"], cwd=REPO)
    S["commits"] = [dict(zip(("sha", "time", "author", "subject"), ln.split("|", 3))) for ln in out.splitlines() if ln.count("|") >= 3] if code == 0 else []
    refresh_ours()


OUR_FILES = {
    "cal": "takeoff_calibration.py",
    "ref": "ref_hover.py",
    "refy": "ref_hover.py",
    "refa": "ref_hover.py",
    "refya": "ref_hover.py",
    "orb": "rise10.py",
}
our_sha = {}


def refresh_ours():
    """The commit each of our own run options is at: the last commit on this checkout that touched its file
    (with a + when the file on disk has changes that are not committed yet)."""
    for prog, fname in OUR_FILES.items():
        code, out = sh(["git", "log", "-1", "--format=%h", "--", "real/ufo/" + fname], cwd=REPO)
        dirty = sh(["git", "status", "--porcelain", "--", "real/ufo/" + fname], cwd=REPO)[1].strip() != ""
        our_sha[prog] = (out.strip() or "?") + ("+" if dirty else "")


def options():
    """One row per commit, commit number first."""
    ours = [[k, f"{our_sha.get(k, '?')} | {v}"] for k, v in OURS.items()]
    return ours + [[c["sha"], f"{c['sha']} | ירון | {c['time']} | {c['subject']}"] for c in S["commits"]]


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
        if keys.kbhit() and keys.getch() == b" ":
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


def load_commit(sha):
    """-> (module, source). Imported from the commit's own file, unchanged.

    wall_hover may import companions (wall_hover_vision). Those are materialised from the
    *same* commit into sys.modules before wall_hover runs, so _yaron_<sha>.py imports work.
    """
    code, src = sh(["git", "show", f"{sha}:real/ufo/wall_hover.py"], cwd=REPO)
    if code != 0:
        raise RuntimeError("cannot read wall_hover.py at " + sha)

    companions_loaded = []
    # Companions first (same commit). Order: vision/core/runtime, then takeoff calibration
    # (wall_hover.run_loop defaults to calibration and imports takeoff_calibration).
    for companion in (
        "wall_hover_vision.py",
        "wall_hover_core.py",
        "wall_hover_runtime.py",
        "takeoff_calibration.py",
    ):
        c_code, c_src = sh(["git", "show", f"{sha}:real/ufo/{companion}"], cwd=REPO)
        if c_code != 0:
            continue
        mod_name = companion[:-3]
        c_path = os.path.join(HERE, f"_yaron_{sha}_{mod_name}.py")
        with open(c_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(c_src)
        sys.modules.pop(mod_name, None)
        c_spec = importlib.util.spec_from_file_location(mod_name, c_path)
        c_mod = importlib.util.module_from_spec(c_spec)
        sys.modules[mod_name] = c_mod
        c_spec.loader.exec_module(c_mod)
        companions_loaded.append(f"{mod_name}@{sha}")

    path = os.path.join(HERE, f"_yaron_{sha}.py")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    sys.modules.pop(f"_yaron_{sha}", None)
    spec = importlib.util.spec_from_file_location(f"_yaron_{sha}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"_yaron_{sha}"] = mod
    spec.loader.exec_module(mod)
    for name in ("push_flight_artifacts_to_git", "push_reference_to_git"):        # never git-push in the air
        if hasattr(mod, name):
            setattr(mod, name, lambda out_dir: None)
    mod.csv = FlushCsv()
    real_note = mod.note
    mod.note = lambda m: (real_note(m), log(m))[0]
    mod._console_loaded_from = sha
    mod._console_companions = list(companions_loaded)
    log(f"console load_commit {sha}: companions={companions_loaded or ['(none)']}")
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


def pack(entry, out_dir):
    """After landing: copy the run to results/<day>/ (h264 so it plays in a browser), add it to the flight log, push."""
    try:
        name = os.path.basename(out_dir); day = name[:8]
        dst = os.path.join(HERE, "results", day); os.makedirs(dst, exist_ok=True)
        src = os.path.join(out_dir, "video.mp4")
        if os.path.exists(src) and os.path.getsize(src) > 20000:
            subprocess.run([FF, "-nostdin", "-loglevel", "error", "-y", "-i", src, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-vf", "scale=640:480:flags=neighbor", os.path.join(dst, name + ".mp4")], timeout=120)
            entry["video"] = f"{day}/{name}.mp4"
        if os.path.exists(os.path.join(out_dir, "log.csv")):
            shutil.copy(os.path.join(out_dir, "log.csv"), os.path.join(dst, name + ".csv")); entry["csv"] = f"{day}/{name}.csv"
        for extra in (
            "udp-replies.csv",
            "flight_wifi_summary.json",
            "flight_local_summary.json",
            "flight_events.json",
            "flight_control_timing.json",
        ):
            src_extra = os.path.join(out_dir, extra)
            if os.path.exists(src_extra):
                shutil.copy(src_extra, os.path.join(dst, f"{name}-{extra}"))
                entry[extra.replace(".", "_")] = f"{day}/{name}-{extra}"
        if os.path.exists(os.path.join(out_dir, "reference.jpg")):
            shutil.copy(os.path.join(out_dir, "reference.jpg"), os.path.join(dst, name + "-reference.jpg"))
            entry["reference"] = f"{day}/{name}-reference.jpg"
        fr = os.path.join(out_dir, "frames")
        if os.path.isdir(fr):
            shutil.rmtree(os.path.join(dst, name + "-frames"), ignore_errors=True); shutil.copytree(fr, os.path.join(dst, name + "-frames"))
        runs = load_runs(); runs.append(entry); save_runs(runs)
        json.dump(runs, open(os.path.join(dst, "runs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        sh(["git", "add", "real/ufo/results"], cwd=REPO)
        sh(["git", "commit", "-q", "-m", f"Toy drone flight {name} ({entry['program']})"], cwd=REPO)
        code, _ = sh(["git", "push", "-q"], cwd=REPO, timeout=60)
        S["note"] = f"הטיסה {name} נארזה ליומן" + (" ועלתה למאגר" if code == 0 else ", ההעלאה למאגר נכשלה (אין אינטרנט?)")
    except Exception as e:
        S["note"] = "אריזת הטיסה נכשלה: " + repr(e)
    log(S["note"])


def run_flight(program):
    """Film, run, pack. Everything the flight does (time in the air, pitch, lock, landing) is the chosen code's
    own: the options its main() gets when it is run with no arguments."""
    refresh_ours()
    mod = src = None
    if not program:
        program = DEFAULT_PROGRAM
    if program == "cal":
        secs, trim = 8.0, 0                                     # supervised probe; no stabilization trim
    elif program in REF_FILES:
        secs, trim = 20.0, -30                                  # ref_hover main(): --fly 20, --pitch-trim -30
    elif program == "orb":
        secs, trim = rise10.HOVER_DEFAULT_S, 0                  # rise10 main(): --hover, --pitch-trim 0
    else:
        mod, src = load_commit(program)
        secs, trim = code_default(src, "--fly", 10.0), int(code_default(src, "--pitch-trim", 0.0))
    entry = dict(id="", when=time.strftime("%Y-%m-%d %H:%M:%S"), program=program, commit=our_sha.get(program, program),
                 label=label_of(program), secs=secs, trim=trim,
                 result="", held="")
    keys.q.clear()
    S.update(running=True, pre=True, tele={}, note="", current=dict(entry, started=time.time() + 1.0, dir=None))
    log("מצלם שנייה לפני ההמראה")
    t_pre = time.time()
    while time.time() - t_pre < 1.0:                     # camera only: no packets beyond the usual keep-alive
        if keys.q:                                       # stopped before takeoff: nothing flew, nothing to pack
            keys.q.clear(); S.update(running=False, pre=False); log("בוטל לפני ההמראה"); return
        time.sleep(0.02)
    S["pre"] = False
    # the infrastructure films, runs and packs: takeoff (flag, ARM gesture or anything else) is the code's own
    S["current"]["started"] = time.time()
    return _run_code(program, entry, mod, src, secs, trim)


def _run_code(program, entry, mod, src, secs, trim):
    # Must be before any read/write of module-level video / ufo_fly (SyntaxError otherwise).
    global video, ufo_fly
    out_dir, reason = None, ""
    log(f"המראה: {entry['label']} | לפי הקוד: {secs:.0f} שניות, נטייה {trim:+d}")
    try:
        if program == "cal":
            from takeoff_calibration import run_supervised_calibration_flight

            log("takeoff_cal: supervised probe (opt-in; no wall-hover HOLD/stabilization)")
            reason, out_dir = run_supervised_calibration_flight(
                drone,
                video,
                keys,
                matcher_path=os.path.join(HERE, "wall_flow_v3.py"),
                store_path=os.path.join(HERE, "takeoff_calibration.json"),
                observe_s=min(3.0, float(secs)),
                max_total_s=max(8.0, float(secs)),
                note=log,
                commit=our_sha.get("cal"),
                land_fn=land_like_code,
            )
            # Runner lands/emergencies before analysis. Re-assert emergency on stop.
            if reason == "stop" or "stop" in str(reason):
                try:
                    drone.emergency()
                except Exception:
                    pass
        elif program in REF_FILES:
            ref = cv2.imread(os.path.join(HERE, REF_FILES[program]))
            reason, out_dir = ref_hover.fly(drone, video, secs, ref_hover.Control(pitch_trim=trim), ref_hover.RefTracker(ref), keys,
                                            takeoff=REF_TAKEOFF.get(program, "program"))
        elif program == "orb":
            reason, out_dir = rise10.hover_flight(drone, video, secs, trim, keys)
        else:                                    # as in its main(): controller, matcher, run_loop, then its landing
            # Diagnostic default: zero learned trim (wall_hover --load-trim restores trim.json).
            trim_vec = (
                mod.default_flight_trim(False)
                if hasattr(mod, "default_flight_trim")
                else (0.0, 0.0, 0.0)
            )
            ctrl = mod.WallHoverControl(pitch_bias=trim, trim=trim_vec)
            kw = {"settle": code_default(src, "--settle", 2.0)} if "--settle" in src else {}
            sig = inspect.signature(mod.run_loop)
            call_kw = dict(kw)
            if "persist_trim" in sig.parameters:
                call_kw["persist_trim"] = False
            if "fly" in sig.parameters:
                call_kw["fly"] = True
            safety_done = {"v": False}

            def _safety_cb(kind):
                safety_done["v"] = True
                if kind == "emergency":
                    return
                land_like_code()

            if "on_safety_action" in sig.parameters:
                call_kw["on_safety_action"] = _safety_cb
            # Pre-flight: long-lived console keeps one ufo_fly import + Video/Drone.
            # load_commit() refreshes wall_hover* from Git but NOT ufo_fly — so a
            # console started before take_if_newer existed still has a stale Video
            # class even after selecting a newer commit. Reload ufo_fly from disk
            # and recreate Video only (never recreate/disconnect Drone mid-session
            # beyond this pre-flight Video swap). After pulling ufo_fly.py changes,
            # restarting the console process remains the reliable requirement.
            # (Does not implement commit-specific ufo_fly loading; keep compatible
            # with simpler process-global driver refresh.)
            if not callable(getattr(video, "take_if_newer", None)) or not callable(
                getattr(video, "camera_stats", None)
            ):
                log(
                    "console: live Video lacks decoder snapshot API — reloading "
                    "ufo_fly from disk then recreating Video (Drone link kept). "
                    "If this still fails, restart the console process."
                )
                try:
                    from wall_hover_runtime import reload_ufo_fly_driver

                    ufo_fly = reload_ufo_fly_driver(log)
                except Exception as e:
                    log(f"console: ufo_fly reload failed: {e!r}; trying importlib.reload")
                    try:
                        ufo_fly = importlib.reload(ufo_fly)
                    except Exception as e2:
                        log(f"console: importlib.reload(ufo_fly) failed: {e2!r}")
                try:
                    if hasattr(video, "stop") and hasattr(video.stop, "set"):
                        video.stop.set()
                except Exception:
                    pass
                video = ufo_fly.Video()
            log(
                f"console run_loop sha={getattr(mod, '_console_loaded_from', '?')} "
                f"companions={getattr(mod, '_console_companions', [])} "
                f"persist_trim={call_kw.get('persist_trim', 'n/a')} "
                f"on_safety_action={'yes' if 'on_safety_action' in call_kw else 'no'} "
                f"video_class={type(video).__module__}.{type(video).__qualname__} "
                f"take_if_newer={callable(getattr(video, 'take_if_newer', None))} "
                f"camera_stats={callable(getattr(video, 'camera_stats', None))} "
                f"ufo_fly_file={getattr(ufo_fly, '__file__', '?')} "
                f"ping_api={callable(getattr(drone, 'get_link_snapshot', None))}"
            )
            # Ensure Wi-Fi diagnostics on the long-lived drone before this flight.
            ensure_drone_tx_observability(drone)
            reason, out_dir = mod.run_loop(
                drone, video, secs, ctrl, os.path.join(HERE, "wall_flow_v3.py"), keys,
                **call_kw,
            )
            # Older commits: land after return. New commits: already landed via callback.
            if reason != "stop" and not safety_done["v"]:
                land_like_code()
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
 .bar{height:10px;background:#14171c;border-radius:5px;position:relative}.bar i{position:absolute;top:0;height:10px;border-radius:5px}
 .mixnote{font-size:11px;color:#8b93a3;margin-top:4px}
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
</style></head><body><div class="page">
<div class="bar">
 <select id="prog"></select>
 <button id="fly" onclick="runStop()">הרצה</button>
 <button id="stop" onclick="key('stop')">כבה מנועים (רווח)</button>
 <button class="small" onclick="post('/refresh')">רענן קומיטים</button>
 <button class="small" id="w_drone" onclick="post('/wifi',{to:'drone'})">התחבר לרחפן</button>
 <span id="lamps" style="display:flex;gap:6px"></span>
 <span id="net" style="font-size:13px;color:#aab"></span>
</div>
<div class="note" id="note"></div>
<div class="live">
 <div><img id="cam" alt="וידאו חי מהרחפן"><video id="rv" style="display:none;width:100%;max-height:60vh;border-radius:10px;background:#000" playsinline></video></div>
 <div class="card"><div id="status">מתחבר...</div>
  <h2>הריצה הנוכחית</h2><div class="kv" id="cur"></div>
  <h2 style="margin-top:10px">מה הקוד פוקד עכשיו</h2><div id="mix"></div>
  <h2 style="margin-top:10px">הקופסה השחורה</h2><div class="kv" id="tele"></div>
  <div id="log"></div></div>
</div>
<div class="card" style="margin-top:10px"><h2>כיול גז המראה (ייעוץ בלבד)</h2>
 <div class="mixnote">לא מחיל אוטומטית על הטיסה. לא מריץ ניסיונות חוזרים. תוצאה פיזית לפי אישור מפעיל.</div>
 <div class="kv" id="calbox"></div>
 <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px">
  <select id="cal_phys"><option value="GROUNDED">על הקרקע</option><option value="LIFTED">המריא</option><option value="EXCESSIVE">תנועה מופרזת</option><option value="UNKNOWN">לא ידוע</option></select>
  <input id="cal_trial" placeholder="trial_id" style="min-width:220px">
  <button class="small" onclick="calLabel()">אשר תוצאה פיזית</button>
  <button class="small" onclick="calNewSession()">סשן סוללה חדש</button>
  <button class="small" onclick="calReset()">איפוס כיול</button>
 </div>
</div>
<div class="card" style="margin-top:10px"><h2>יומן טיסות</h2>
 <table><thead><tr><th>מתי</th><th>קומיט</th><th>מה הורץ</th><th>שניות (קוד)</th><th>נטייה (קוד)</th><th>איך נגמר</th><th>החזיק</th><th>קבצים</th></tr></thead><tbody id="runs"></tbody></table>
 </div>
</div>
<script>
const $=id=>document.getElementById(id); let lastLog='', lastProgs='', lastRuns='';
let API='';
const post=(u,b)=>fetch(API+u,{method:'POST',body:JSON.stringify(b||{})});
const key=k=>{ if(!VIEW) post('/key',{k}); };
async function calLabel(){ const trial_id=$('cal_trial').value.trim(); if(!trial_id) return;
 await post('/calibration',{action:'label',trial_id,physical:$('cal_phys').value}); }
async function calReset(){ if(!confirm('לאפס את מאגר הכיול?')) return; await post('/calibration',{action:'reset'}); }
async function calNewSession(){ await post('/calibration',{action:'new_session',battery:prompt('מזהה סוללה/סשן (אופציונלי)')||''}); }
function drawCal(c){ if(!$('calbox')) return; if(!c||!c.ok){ $('calbox').innerHTML=kv({'סטטוס':(c&&c.error)||'אין'}); return; }
 const r=c.recommendation||{};
 $('calbox').innerHTML=kv({'ייעוץ בלבד':'כן','המלצה (offset)':r.recommended_offset,'סיבה':r.reason,
  'לא מספיק (מקס)':r.highest_insufficient,'מספיק (מינ)':r.lowest_sufficient,'probe הבא':r.next_probe,
  'מונוטוניות':r.monotonicity_ok?'תקינה':(r.monotonicity_note||'חשודה'),'ניסויים':c.n_trials,
  'סשן':(c.session&&c.session.session_id)||'','סוללה':(c.session&&c.session.battery_or_session_id)||''});
 const last=(c.recent_trials||[])[0]; if(last&&!$('cal_trial').value) $('cal_trial').value=last.trial_id||'';
}
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let isRunning=false; let VIEW=!!window.VIEW;
function viewOnly(){ ['stop','w_drone'].forEach(i=>$(i)&&$(i).remove()); document.querySelectorAll('button.small').forEach(b=>b.remove()); }
if(VIEW){                // the server page opened on the PC that runs the console: same page, full control through it
 document.querySelectorAll('button').forEach(b=>b.style.visibility='hidden');
 const ac=new AbortController(); setTimeout(()=>ac.abort(),1500);
 fetch('http://localhost:8765/ping',{cache:'no-store',signal:ac.signal}).then(r=>r.ok&&r.json())
  .then(j=>{ if(j&&j.console){ API='http://localhost:8765'; VIEW=false; $('cam').src=API+'/stream'; lastProgs=''; } })
  .catch(()=>{}).finally(()=>{ if(VIEW) viewOnly(); document.querySelectorAll('button').forEach(b=>b.style.visibility=''); });
}
function runStop(){
 if(mode==='replay'){ const v=$('rv'); if(v.paused){ if(v.ended) v.currentTime=0; v.play(); } else live(); return; }   // Play, or Stop = back to live
 if(VIEW) return;
 if(isRunning){ key('land'); return; }
 const o=$('prog').selectedOptions[0]; if(o&&confirm('להריץ את: '+o.textContent+'?')) post('/fly',{program:$('prog').value});
}
document.addEventListener('keydown',e=>{ if(!VIEW&&e.code==='Space'&&!['INPUT','SELECT'].includes(e.target.tagName)){e.preventDefault();key('stop');} });
let RUNS=[], mode='live', rec=null, recRows=[], recHead=[];
function live(){ mode='live'; rec=null; const v=$('rv'); v.pause(); v.style.display='none'; $('cam').style.display='block'; }
async function openRun(i){
 const x=RUNS[i]; if(!x||!x.video){ alert('לריצה הזו אין סרטון'); return; }
 if(isRunning) return;                                   // never while something flies
 mode='replay'; rec=x; const v=$('rv'); $('cam').style.display='none'; v.style.display='block';
 v.src=API+'/media/'+x.video; v.currentTime=0;
 recRows=[]; recHead=[];
 if(x.csv){ const t=await (await fetch(API+'/media/'+x.csv)).text(); const L=t.trim().split(/\\r?\\n/); recHead=L[0].split(','); recRows=L.slice(1).map(l=>l.split(',')); }
 showRec(); window.scrollTo({top:0,behavior:'smooth'});
}
function recRow(){ if(!recRows.length) return null; const i=Math.min(recRows.length-1,Math.floor($('rv').currentTime*20)); const o={}; recHead.forEach((h,k)=>o[h]=recRows[i][k]); return o; }
function showRec(){
 const x=rec; if(!x) return;
 { const t=recRow()||{}; drawMix(t.roll, t.pitch, t.thr, t.yaw); }
 $('cur').innerHTML=kv({'קומיט':x.commit||x.program,'מה רץ':x.label,'מתי':x.when,'שניות (קוד)':x.secs,'נטייה (קוד)':x.trim,'איך נגמר':x.result,'החזיק':x.held});
 const t=recRow()||{};
 const pick={'זמן':t.t,'שלב':t.phase,'יש תמונה':t.ok==='1'?'כן':(t.ok==='0'?'לא':''),'הצידה (px)':t.x,'גובה (px)':t.y,'גודל':t.s,'נקודות':t.n,'סיבוב':t.yaw,'גלגול':t.roll,'עלרוד':t.pitch,'גז':t.thr};
 Object.keys(pick).forEach(k=>{ if(pick[k]===undefined||pick[k]==='') delete pick[k]; });
 $('tele').innerHTML=Object.keys(pick).length?kv(pick):'<b>אין קופסה שחורה לריצה הזו</b><span></span>';
 const v=$('rv'); $('status').textContent='צפייה בריצה '+x.when+' | '+v.currentTime.toFixed(1)+' / '+(isFinite(v.duration)?v.duration.toFixed(1):'?')+' שניות'; $('status').style.color='#7fb0ff';
}
$('rv').addEventListener('timeupdate',()=>{ if(mode==='replay') showRec(); });
const recBtn=()=>{ if(mode!=='replay') return; const v=$('rv'); $('fly').textContent=v.paused?'Play':'Stop'; $('fly').style.background=v.paused?'#2f6fed':'#b7791f'; };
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
 const bar=(name,v,txt)=>{const w=Math.min(50,Math.abs(v)/127*50); return '<span>'+name+'</span><div class="bar"><i style="background:'+(v>=0?'#3ccf5a':'#f25757')+';'+(v>=0?'left:50%':'right:50%')+';width:'+w+'%"></i></div><span style="direction:ltr">'+(v>0?'+':'')+Math.round(v)+' '+txt+'</span>';};
 el.innerHTML='<div class="quad"><div class="nose">▲ קדימה</div>'+mot('FL','שמאל-קדימה',0,14)+mot('FR','ימין-קדימה',148,14)+mot('RL','שמאל-אחורה',0,106)+mot('RR','ימין-אחורה',148,106)+yawTxt+'</div>'
  +'<div class="sticks">'+bar('גז',t,t>0?'למעלה':(t<0?'למטה':''))+bar('עלרוד',p,p<0?'אחורה':(p>0?'קדימה':''))+bar('גלגול',r,r>0?'ימינה':(r<0?'שמאלה':''))+bar('סיבוב',y,y>0?'ימינה':(y<0?'שמאלה':''))+'</div>'
  +'<div class="mixnote">המספרים במנועים הם הערכה: ערבוב X רגיל של הפקודות שהקוד שלח (סטייה מ-128). הבקר של הרחפן מערבב בעצמו ומוסיף ייצוב, ומהירות המנועים בפועל לא נמדדת.</div>';
}
const kv=o=>Object.entries(o).map(([k,v])=>'<b>'+esc(k)+'</b><span>'+esc(v)+'</span>').join('');
let runsT=0;
async function runs(){
 if(Date.now()-runsT<3000) return; runsT=Date.now();
 const r=await (await fetch(API+'/runs')).json(); const j=JSON.stringify(r); if(j===lastRuns) return; lastRuns=j;
 RUNS=r; $('runs').innerHTML=r.slice().reverse().map((x,i)=>'<tr class="run" onclick="openRun('+(r.length-1-i)+')">'+
  '<td class="num">'+esc(x.when)+'</td><td class="num">'+esc(x.commit||x.program)+'</td><td>'+esc(x.label)+'</td><td class="num">'+esc(x.secs)+'</td><td class="num">'+esc(x.trim)+'</td>'+
  '<td>'+esc(x.result)+'</td><td class="num">'+esc(x.held)+'</td><td>'+
  (x.video?'<span style="color:#7fb0ff">וידאו</span> ':'')+
  (x.csv?'<a href="'+API+'/media/'+x.csv+'" target="_blank" onclick="event.stopPropagation()">CSV</a> ':'')+(x.reference?'<a href="'+API+'/media/'+x.reference+'" target="_blank" onclick="event.stopPropagation()">ייחוס</a>':'')+'</td></tr>').join('')
  || '<tr><td colspan="8">עוד אין טיסות ביומן</td></tr>';
}
function viewTick(s){
 // same page as the PC, but nothing here touches the drone
 const pc=s.pc_age<5, ok=pc&&s.drone_age<2&&s.video_age<2, c=s.current, t=s.tele||{};
 $('fly').style.display='none'; $('prog').disabled=!!s.running;
 const sel=s.options.find(o=>c&&o[0]===c.program); if(s.running&&sel) $('prog').value=sel[0];
 $('status').textContent=!pc?'המחשב שמחובר לרחפן לא מחובר כרגע':(s.running?(s.pre?'מצלם שנייה לפני ההמראה...':('בטיסה: '+Math.floor(s.elapsed)+' שניות')):(ok?'הרחפן מוכן (צפייה בלבד)':'אין קשר לרחפן'));
 $('status').style.color=!pc?'#f25757':(s.running?'#f0b429':(ok?'#3ccf5a':'#f25757'));
 const lamp=(on,tx)=>'<span style="padding:6px 10px;border-radius:14px;font-size:13px;font-weight:600;background:'+(on?'#1f5f33':'#5a2626')+'">'+tx+(on?' ✓':' ✗')+'</span>';
 $('lamps').innerHTML=lamp(pc,'מחשב הרחפן')+lamp(ok,'רחפן');
 $('net').innerHTML='צפייה בלבד. במחשב של הרחפן: <a href="http://localhost:8765/">פתח את השליטה</a> (או אשר בדפדפן גישה לרשת המקומית)';
 $('cur').innerHTML=c?kv({'קומיט':c.commit,'מה רץ':c.label,'התחיל':c.when,'שניות':c.secs,'נטייה אחורה':c.trim}):'<b>עוד לא הורצה טיסה</b><span></span>';
 if(s.running) drawMix(t.out_roll,t.out_pitch,t.out_thr,t.out_yaw); else drawMix();
 $('tele').innerHTML=Object.keys(t).length?kv({'זמן':t.t,'שלב':t.phase,'יש תמונה':t.ok==='1'?'כן':(t.ok==='0'?'לא':''),'הצידה (px)':t.x,'גובה (px)':t.y,'גודל':t.s,'נקודות':t.n,
    'סיבוב שנשלח':t.out_yaw,'גלגול שנשלח':t.out_roll,'עלרוד שנשלח':t.out_pitch,'גז שנשלח':t.out_thr}):'<b>יופיע בזמן הטיסה</b><span></span>';
 $('note').textContent='';
 const l=(s.log||[]).join('\\n'); if(l!==lastLog){lastLog=l;$('log').textContent=l;$('log').scrollTop=1e9;}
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
async function tick(){
 try{
  const s=await (await fetch(API+'/state')).json();
  const opts=JSON.stringify(s.options); if(opts!==lastProgs){ lastProgs=opts; const keep=$('prog').value;
    $('prog').innerHTML=s.options.map(o=>'<option value="'+o[0]+'">'+esc(o[1])+'</option>').join('');
    if(keep && s.options.some(o=>o[0]===keep)) $('prog').value=keep;
    else if(s.options.length) $('prog').value=s.options[0][0];
    flowOptions(s.options); }
  $('prog').onchange=()=>{ if(mode==='replay') live(); flowLoad(); };

  const ok=s.drone_age<2&&s.video_age<2, c=s.current;
  isRunning=s.running;
  if(s.running&&mode==='replay') live();                   // a run started: back to the live picture
  if(mode==='replay'){ const v=$('rv'); $('fly').style.display=''; $('fly').textContent=v.paused?'Play':'Stop'; $('fly').style.background=v.paused?'#2f6fed':'#b7791f'; $('fly').disabled=false; $('prog').disabled=false; runs(); setTimeout(tick,300); return; }
  if(VIEW){ viewTick(s); runs(); setTimeout(tick,300); return; }
  $('fly').style.display='';
  $('fly').textContent=s.running?'עצור':'הרצה'; $('fly').style.background=s.running?'#b7791f':'#2fa84f';
  $('status').textContent=s.running?(s.pre?'מצלם שנייה לפני ההמראה...':s.arming?'ARM: מפעיל מנועים...':('רץ: '+Math.floor(s.elapsed)+' שניות')):(ok?'מוכן להרצה':'אין קשר לרחפן (רשת: '+(s.ssid||'לא מחובר')+')');
  $('status').style.color=s.running?'#f0b429':(ok?'#3ccf5a':'#f25757');
  $('fly').disabled=!s.running&&!ok; $('prog').disabled=s.running;
  const onD=s.ssid===s.drone_ssid;
  $('w_drone').style.display=onD?'none':''; $('w_drone').disabled=s.running;
  const lamp=(on,t)=>'<span style="padding:6px 10px;border-radius:14px;font-size:13px;font-weight:600;background:'+(on?'#1f5f33':'#5a2626')+'">'+t+(on?' ✓':' ✗')+'</span>';
  $('lamps').innerHTML=lamp(ok,'רחפן')+lamp(s.internet,'אינטרנט');
  $('net').textContent=onD?(ok?'':'מחכה לתשובה ולווידאו מהרחפן...'):'המחשב לא מחובר לרשת של הרחפן';
  $('cur').innerHTML=c?kv({'קומיט':c.commit,'מה רץ':c.label,'התחיל':c.when,'שניות':c.secs,'נטייה אחורה':c.trim,'תיקייה':(c.dir||'').split(/[\\\\/]/).pop()}):'<b>עוד לא הורצה טיסה מאז שהאתר עלה</b><span></span>';
  const t=s.tele||{};
  if(s.running) drawMix(t.out_roll,t.out_pitch,t.out_thr,t.out_yaw); else drawMix();
  $('tele').innerHTML=Object.keys(t).length?kv({'זמן':t.t,'שלב':t.phase,'יש תמונה':t.ok==='1'?'כן':(t.ok==='0'?'לא':''),'הצידה (px)':t.x,'גובה (px)':t.y,'גודל':t.s,'נקודות':t.n,
     'סיבוב שנשלח':t.out_yaw,'גלגול שנשלח':t.out_roll,'עלרוד שנשלח':t.out_pitch,'גז שנשלח':t.out_thr}):'<b>יופיע בזמן הטיסה</b><span></span>';
  $('note').textContent=[s.fetch_note,s.note].filter(Boolean).join(' | ');
  const l=s.log.join('\\n'); if(l!==lastLog){lastLog=l;$('log').textContent=l;$('log').scrollTop=1e9;}
  drawCal(s.takeoff_calibration);
  runs();
 }catch(e){$('status').textContent='השרת לא עונה';}
 setTimeout(tick,300);
}
window.addEventListener('load',()=>setTimeout(()=>{$('cam').src=API+'/stream';},50));
tick();
</script></body></html>"""


def _takeoff_cal():
    """Lazy-load advisory takeoff calibration store (never auto-applies throttle)."""
    from takeoff_calibration import TakeoffCalibration

    path = os.path.join(HERE, "takeoff_calibration.json")
    return TakeoffCalibration(path=path)


def calibration_public_state():
    try:
        cal = _takeoff_cal()
        rec = cal.recommendation()
        recent = []
        for t in cal.trials[-8:]:
            recent.append(
                {
                    "trial_id": t.trial_id,
                    "flight_id": t.flight_id,
                    "throttle_offset": t.throttle_offset,
                    "trial_outcome": t.trial_outcome,
                    "physical_outcome": t.physical_outcome,
                    "vision_quality": t.vision_quality,
                    "eligibility": t.eligibility,
                    "exclusion_reason": t.exclusion_reason,
                    "raises_throttle_evidence": t.raises_throttle_evidence,
                }
            )
        return {
            "ok": True,
            "advisory_only": True,
            "auto_apply": False,
            "session": {
                "session_id": cal.session.session_id,
                "battery_or_session_id": cal.session.battery_or_session_id,
                "thr_min": cal.session.thr_min,
                "thr_max": cal.session.thr_max,
            },
            "recommendation": rec,
            "recent_trials": recent,
            "n_trials": len(cal.trials),
        }
    except Exception as e:
        return {"ok": False, "error": str(e), "advisory_only": True, "auto_apply": False}


def state_dict():
    cur = S["current"]
    return dict(S, options=options(),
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
    R = Relay(token)
    while True:
        try:
            have = set(json.loads(R.req("GET", "/push/have")))
            want = [r.get(k) for r in load_runs() for k in ("csv", "reference", "video") if r.get(k)]
            for rel in reversed(want):                      # newest flight first
                f = os.path.join(HERE, "results", *rel.split("/"))
                if rel not in have and os.path.isfile(f):
                    from urllib.parse import quote
                    R.req("POST", "/push/media?f=" + quote(rel), open(f, "rb").read(), timeout=120)
                    have.add(rel)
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
        if self.path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/ping":
            self._send(200, b'{"console":true}')
        elif self.path == "/state":
            self._send(200, json.dumps(state_dict()).encode())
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
            allowed = {r.get(k) for r in load_runs() for k in ("video", "csv", "reference")}
            path = os.path.join(HERE, "results", *rel.split("/"))
            if rel not in allowed or not os.path.isfile(path):
                self.send_error(404); return
            ctype = {"mp4": "video/mp4", "csv": "text/plain; charset=utf-8", "jpg": "image/jpeg"}.get(rel.rsplit(".", 1)[-1], "application/octet-stream")
            self._send(200, open(path, "rb").read(), ctype)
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
        elif self.path == "/calibration":
            self._send(200, json.dumps(calibration_public_state(), ensure_ascii=False).encode("utf-8"))
        elif self.path == "/decisions":
            self.send_response(302)
            self.send_header("Location", "/?decisions")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/dec/runs":
            import decisions
            self._send(200, json.dumps(decisions.runs(load_runs), ensure_ascii=False).encode("utf-8"))
        elif self.path.startswith("/dec/data"):
            import decisions
            from urllib.parse import parse_qs, urlparse
            rid = (parse_qs(urlparse(self.path).query).get("id") or [""])[0]
            run = next((r for r in decisions.runs(load_runs) if r["id"] == rid), None)
            if run is None:
                self.send_error(404)
                return
            self._send(200, json.dumps(decisions.data(run), ensure_ascii=False).encode("utf-8"))
        elif self.path.startswith("/frames/"):
            # Serve saved decision/reference frames for the decisions viewer.
            rel = self.path[len("/frames/"):].split("?")[0]
            path = os.path.join(HERE, "results", *rel.split("/"))
            if ".." in rel.split("/") or not os.path.isfile(path):
                self.send_error(404)
                return
            self._send(200, open(path, "rb").read(), "image/jpeg")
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
                if not S["running"]:
                    drone.emergency()                    # also works with no program running
                log("נלחץ: כבה מנועים")
            else:
                keys.q.append(b"l"); log("נלחץ: עצור (נחיתה וסיום הריצה)")
        elif self.path == "/fly":
            ready = drone.last_reply and time.time() - drone.last_reply < 2 and video_t[0] and time.time() - video_t[0] < 2
            prog = str(d.get("program", "") or DEFAULT_PROGRAM)
            valid = prog in OURS or any(c["sha"] == prog for c in S["commits"])
            if S["running"] or not ready or not valid:
                self._send(409, b'{"ok":false}'); return
            threading.Thread(target=run_flight, args=(prog,), daemon=True).start()
        elif self.path == "/refresh":
            threading.Thread(target=refresh_commits, daemon=True).start()
        elif self.path == "/wifi":
            if not S["running"]:
                threading.Thread(target=switch_wifi, args=(SSID,), daemon=True).start()
        elif self.path == "/calibration":
            # Advisory labeling / session management only — never applies throttle or auto-flies.
            try:
                from takeoff_calibration import PhysicalOutcome

                cal = _takeoff_cal()
                action = str(d.get("action") or "")
                if action == "reset":
                    cal.reset(); log("takeoff calibration reset")
                elif action == "new_session":
                    cal.new_session(battery_or_session_id=(d.get("battery") or None) or None)
                    log("takeoff calibration new session")
                elif action == "label":
                    tid = str(d.get("trial_id") or "")
                    phys = PhysicalOutcome(str(d.get("physical") or "UNKNOWN"))
                    cal.set_operator_outcome(tid, phys)
                    log(f"takeoff calibration label {tid[:8]}… -> {phys.value}")
                elif action == "ingest":
                    csv_rel = str(d.get("csv") or "")
                    path = os.path.join(HERE, "results", *csv_rel.split("/")) if csv_rel else ""
                    if not path or not os.path.isfile(path):
                        self._send(404, b'{"ok":false,"error":"csv not found"}'); return
                    frames = d.get("frames")
                    frames_path = os.path.join(HERE, "results", *str(frames).split("/")) if frames else None
                    phys = PhysicalOutcome(str(d.get("physical") or "UNKNOWN"))
                    cal.ingest_flight(path, frames_dir=frames_path, operator_physical=phys)
                    log(f"takeoff calibration ingest {csv_rel}")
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


def ensure_drone_tx_observability(d):
    """Console always uses live ufo_fly.Drone; guarantee TX / ping / reply snapshot APIs."""
    if not hasattr(d, "tx_lock"):
        d.tx_lock = threading.Lock()
    if not hasattr(d, "tx_log"):
        d.tx_log = dict(seq=0, t_mono=0.0, ok=False, roll=0, pitch=0, thr=0, yaw=0)
    if not hasattr(d, "tx_seq"):
        d.tx_seq = 0
    if not hasattr(d, "note_stick_request"):
        def _note():
            with d.tx_lock:
                d.tx_log = dict(d.tx_log, req_t_mono=time.time())
        d.note_stick_request = _note
    if not hasattr(d, "get_tx_snapshot"):
        def _snap():
            with d.tx_lock:
                return dict(d.tx_log)
        d.get_tx_snapshot = _snap
    # Wi-Fi / UDP reply diagnostics used by wall-hover CSV.
    if hasattr(d, "ensure_ping_monitor"):
        d.ensure_ping_monitor()
    if not hasattr(d, "reset_link_stats"):
        def _reset():
            if hasattr(d, "ping_lock") and hasattr(d, "ping_samples"):
                with d.ping_lock:
                    d.ping_samples = []
                    d.ping_timeout_count = 0
                    d.consecutive_ping_timeouts = 0
            if hasattr(d, "reply_lock"):
                with d.reply_lock:
                    d.reply_count = 0
                    if hasattr(d, "_reply_events"):
                        d._reply_events.clear()
                    d._max_reply_gap_s = 0.0
                    d._reply_payload_hist = {}
        d.reset_link_stats = _reset
    if not hasattr(d, "get_link_snapshot"):
        def _link(now_mono=None):
            last = getattr(d, "last_reply", 0.0) or 0.0
            return dict(
                ping_ms=getattr(d, "ping_ms", None),
                ping_age_ms=None,
                reply_age_s=(None if not last else max(0.0, time.time() - float(last))),
                last_reply_hex=getattr(d, "reply", "") or "",
                reply_count=int(getattr(d, "reply_count", 0) or 0),
                ping_timeout_count=int(getattr(d, "ping_timeout_count", 0) or 0),
                consecutive_ping_timeouts=int(getattr(d, "consecutive_ping_timeouts", 0) or 0),
            )
        d.get_link_snapshot = _link
    if not hasattr(d, "drain_reply_events"):
        d.drain_reply_events = lambda: []
    if not hasattr(d, "wifi_flight_summary"):
        d.wifi_flight_summary = lambda: {}
    return d


if __name__ == "__main__":
    drone, video = ensure_drone_tx_observability(ufo_fly.Drone()), ufo_fly.Video()
    refresh_ours()                                        # our commit numbers are local: show them from the start
    for target in (watch, telemetry, refresh_commits):
        threading.Thread(target=target, daemon=True).start()
    start_relay()
    print(f"flight console: http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
