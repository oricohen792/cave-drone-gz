"""Flowchart of a run option, taken from what its code DOES, the same way for every option (ours and Yaron's).

    python flowtrace.py <program>      program = a console option: ref / refa / orb / <sha of wall_hover.py>

The option runs exactly as the console runs it (console._run_code, then the console's landing), but against a fake
drone and a recorded flight instead of the real ones: no packet leaves the PC, no file of the real flights changes.
Everything it sends is recorded in the remote's basic blocks: throttle, pitch, roll, yaw sticks, the takeoff and land
flags, motors off (and the ARM throttle gesture). That is split by the code's own phases (the "phase" column of its
black box) into blocks, and each stick in a block is described the same way for every code: held at a value,
following a measurement of the picture (sideways / height / size), ramping, or changing.

Out: flights/flow/<key>.json (key = program + version), which the console shows as the flowchart and compares.
"""
import csv, glob, json, os, sys, tempfile, threading, time

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
FLOW_DIR = os.path.join(HERE, "flights", "flow")
# the recorded flight every option is run on (takeoff flag at t=0, on the floor ~3 s, then up near the wall)
RECORDING = os.path.join(HERE, "flights", "20261213-163638-wallhover", "frames")
RECORDING_NAME = "טיסה 13/12 16:36"
FLAGS = {0x01: "takeoff", 0x02: "land", 0x04: "off", 0x80: "calibrate"}
CH = ("thr", "pitch", "roll", "yaw")
MEAS = {"x": "הצידה בתמונה", "y": "גובה בתמונה", "s": "גודל התמונה (מרחק)"}


class FakeDrone:
    """The interface the codes use (ufo_fly.Drone), recording instead of sending."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active, self.armed = False, False
        self.sticks = dict(roll=128, pitch=128, thr=128, yaw=128)
        self.flag, self.flag_until = 0, 0.0
        self.stop = threading.Event()
        self.t0 = time.time()
        self.events, self.samples = [], []
        threading.Thread(target=self._sample, daemon=True).start()

    @property
    def last_reply(self):
        return time.time()

    def t(self):
        return round(time.time() - self.t0, 2)

    def press(self, flag, secs):
        self.events.append(dict(t=self.t(), kind=FLAGS.get(flag, hex(flag)), secs=secs))
        self.active, self.flag, self.flag_until = True, flag, time.time() + secs

    def emergency(self):
        self.events.append(dict(t=self.t(), kind="off", secs=1.5))
        self.flag, self.flag_until = 0x04, time.time() + 1.5

    def land_and_stop(self, *a, **k):
        self.events.append(dict(t=self.t(), kind="land", secs=1.0)); self.emergency()

    def close(self):
        pass

    def _sample(self):
        while not self.stop.is_set():
            with self.lock:
                st = {k: int(self.sticks.get(k, 128)) - 128 for k in CH}
            if self.flag and time.time() > self.flag_until:
                self.flag = 0
            self.samples.append(dict(t=self.t(), active=int(self.active), flag=self.flag, **st))
            time.sleep(0.05)


class ReplayVideo:
    """Frames of a recorded flight, at the times they were recorded (file names carry the time)."""

    def __init__(self, folder):
        self.files = sorted(glob.glob(os.path.join(folder, "*.jpg")))
        self.times = [float(os.path.basename(f).split("_t")[1][:-4]) for f in self.files]
        self.frame, self.fps, self.stop, self.done = None, 20.0, threading.Event(), threading.Event()
        self.frame = cv2.imread(self.files[0])

    def start(self):
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self):
        t0 = time.time()
        for f, t in zip(self.files, self.times):
            while time.time() - t0 < t:
                time.sleep(0.005)
            self.frame = cv2.imread(f)
        time.sleep(0.5)
        self.done.set()


def run(program):
    import console                                     # same run path as a real flight
    tmp = tempfile.mkdtemp(prefix="flowtrace-")
    notes = []
    console.log = lambda m: notes.append(dict(t=drone.t(), text=str(m)))
    console.pack = lambda *a, **k: None
    console.save_runs = lambda *a, **k: None
    console.load_runs = lambda: []
    import rise10, ref_hover
    rise10.HERE = ref_hover.HERE = tmp                 # their black boxes go to a temp folder
    rise10.note = ref_hover.note = lambda m: notes.append(dict(t=drone.t(), text=str(m)))
    console.refresh_ours()
    mod = src = None
    if program in console.REF_FILES:
        secs, trim = 20.0, -30
    elif program == "orb":
        secs, trim = rise10.HOVER_DEFAULT_S, 0
    else:
        mod, src = console.load_commit(program)
        mod.HERE = tmp
        for name in ("save_trim", "share_flow_frames", "push_flight_artifacts_to_git", "push_reference_to_git"):
            if hasattr(mod, name):
                setattr(mod, name, lambda *a, **k: None)
        mod.note = lambda m: notes.append(dict(t=drone.t(), text=str(m)))
        secs = console.code_default(src, "--fly", 10.0)
        trim = int(console.code_default(src, "--pitch-trim", 0.0))
    video = ReplayVideo(RECORDING)
    drone = FakeDrone()
    console.drone, console.video = drone, video
    console.keys.q.clear()
    entry = dict(label=console.label_of(program), program=program)
    console.S.update(running=True, current=dict(entry, started=time.time(), dir=None))

    def end_when_recording_ends():                       # the recording is short: then the code is asked to land
        video.done.wait()
        if console.S["running"]:
            notes.append(dict(t=drone.t(), text="(ההקלטה נגמרה: הבדיקה לוחצת עצור)"))
            console.keys.q.append(b"l")

    drone.t0 = time.time(); video.start()
    threading.Thread(target=end_when_recording_ends, daemon=True).start()
    t_code_end = [None]
    real_land = console.land_like_code

    def land_marked():
        t_code_end[0] = drone.t(); real_land()
    console.land_like_code = land_marked
    console._run_code(program, entry, mod, src, secs, trim)
    if t_code_end[0] is None:
        t_code_end[0] = drone.t()
    time.sleep(0.2); drone.stop.set()
    rows = []
    for f in glob.glob(os.path.join(tmp, "flights", "*", "log.csv")):
        rows = list(csv.DictReader(open(f, encoding="utf-8", errors="replace")))
    return dict(program=program, label=entry["label"], commit=console.our_sha.get(program, program), secs=secs, trim=trim,
                result=entry.get("result", ""), events=drone.events, samples=drone.samples, notes=notes, rows=rows,
                code_end=t_code_end[0])


def describe(vals, meas, ts=None):
    """One stick in one block, the same words for every code: held / follows which picture measurements / ramps."""
    v = np.array(vals, float)
    if len(v) > 8 and np.ptp(v[3:]) <= 2:                # the first moments are the sticks before the code set them
        v = v[3:]
    lo, hi = int(v.min()), int(v.max())
    if hi - lo <= 2:
        m = int(round(v.mean()))
        return "באמצע" if m == 0 else f"קבוע {m:+d}"
    rng = f"(בין {lo:+d} ל-{hi:+d})"
    # what moves it: least squares on the picture measurements and how fast they change
    feats, names = [], []
    for k, arr in meas.items():
        arr = np.asarray(arr, float)
        if len(arr) != len(v) or np.std(arr) < 1e-6:
            continue
        feats.append(arr); names.append(MEAS[k])
        if ts is not None and len(ts) > 3:
            rate = np.gradient(arr, ts)
            if np.std(rate) > 1e-6:
                feats.append(rate); names.append("קצב " + MEAS[k])
    if feats and len(v) >= 15:
        X = np.column_stack(feats + [np.ones(len(v))])
        coef, *_ = np.linalg.lstsq(X, v, rcond=None)
        r2 = 1 - np.var(v - X @ coef) / np.var(v)
        if r2 >= 0.5:
            share = np.abs(coef[:-1]) * np.std(np.column_stack(feats), axis=0)
            top = [names[i] for i in np.argsort(-share) if share[i] >= 0.25 * share.max()][:3]
            return "לפי " + ", ".join(top) + f" {rng}"
    d = np.diff(v)
    if (d >= -1).all():
        return f"עולה {rng}"
    if (d <= 1).all():
        return f"יורד {rng}"
    return f"משתנה {rng}"


def is_arm_gesture(samples):
    """thr low, then high, then low again within 4 s while the motors are on (the ARM gesture)."""
    st, t_low = 0, None
    for s in samples:
        if st == 0 and s["active"] and s["thr"] <= -120:
            st, t_low = 1, s["t"]
        elif st == 1 and s["thr"] >= 120:
            st = 2
        elif st == 2 and s["thr"] <= -120 and s["t"] - t_low < 4:
            return s["t"]
    return None


FLAG_HE = {"takeoff": "דגל המראה", "land": "דגל נחיתה", "off": "כיבוי מנועים", "calibrate": "כיול"}


def blocks(tr):
    """-> uniform blocks: before, the code's phases, the end, the landing."""
    rows, S = tr["rows"], tr["samples"]
    end = tr["code_end"]
    # phase of each moment = the code's own phase column (else one block "flight")
    pt = [(float(r.get("t", 0) or 0), r.get("phase") or "flight") for r in rows if r.get("t")]
    def phase_at(t):
        ph = pt[0][1] if pt else "flight"
        for tt, p in pt:
            if tt <= t:
                ph = p
            else:
                break
        return ph
    def meas_at(ts, key):
        if not rows or key not in rows[0]:
            return []
        xs = np.array([float(r["t"]) for r in rows]); ys = np.array([float(r[key] or 0) for r in rows])
        return np.interp(ts, xs, ys)
    out = [dict(kind="infra", title="לפני", time="שנייה", lines=["האתר מצלם שנייה, הרחפן כבוי"])]
    code_s = [s for s in S if s["t"] <= end]
    segs = []
    for s in code_s:
        ph = phase_at(s["t"])
        if not segs or segs[-1]["phase"] != ph:
            segs.append(dict(phase=ph, s=[]))
        segs[-1]["s"].append(s)
    segs = [g for g in segs if len(g["s"]) >= 3 or g is segs[-1]]
    arm_t = is_arm_gesture(code_s)
    for g in segs:
        t0, t1 = g["s"][0]["t"], g["s"][-1]["t"]
        ts = np.array([s["t"] for s in g["s"]])
        meas = {k: meas_at(ts, k) for k in MEAS}
        lines = []
        for e in tr["events"]:
            if t0 <= e["t"] <= t1 + 0.05 and e["t"] < end - 0.01:     # what comes after the code is the landing block
                lines.append(f"{FLAG_HE.get(e['kind'], e['kind'])} {e['secs']:g} ש' (ב-{e['t']:.1f})")
        if arm_t and t0 <= arm_t <= t1 + 0.05:
            lines.append(f"ARM במחוות גז (נגמר ב-{arm_t:.1f})")
        if not any(s["active"] for s in g["s"]):
            lines.append("מנועים כבויים (אין פקודות)")
        else:
            for ch, he in zip(CH, ("גז", "עלרוד", "גלגול", "סיבוב")):
                lines.append(f"{he}: " + describe([s[ch] for s in g["s"]], meas, ts))
        ev = [n["text"] for n in tr["notes"] if t0 <= n["t"] <= t1 + 0.05 and not n["text"].startswith("wall_hover: thr ramp")
              and "saved" not in n["text"] and "המראה:" not in n["text"]]
        out.append(dict(kind="code", title=g["phase"], time=f"{t0:.1f}-{t1:.1f} ש'", lines=lines, notes=[x[:140] for x in ev[:6]]))
    out.append(dict(kind="end", title="סוף הקוד", time=f"{end:.1f} ש'", lines=[str(tr["result"])[:120] or "-"]))
    land_s = [s for s in S if s["t"] > end]
    ll = [f"{FLAG_HE.get(e['kind'], e['kind'])} {e['secs']:g} ש'" for e in tr["events"] if e["t"] >= end - 0.05]
    if land_s:
        ll.append("גז: " + describe([s["thr"] for s in land_s if s["active"]] or [0], {}))
    out.append(dict(kind="infra", title="נחיתה", time="", lines=ll or ["-"]))
    return out


def key_of(program, commit):
    return f"{program}-{commit}".replace("+", "dirty")


def main():
    program = sys.argv[1]
    tr = run(program)
    os.makedirs(FLOW_DIR, exist_ok=True)
    doc = dict(program=program, label=tr["label"], commit=tr["commit"], made=time.strftime("%Y-%m-%d %H:%M"),
               recording=RECORDING_NAME, secs=tr["secs"], trim=tr["trim"], result=tr["result"], blocks=blocks(tr))
    path = os.path.join(FLOW_DIR, key_of(program, tr["commit"]) + ".json")
    json.dump(doc, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(doc, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
