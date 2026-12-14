"""What a flight's replay shows, taken only from what the program itself recorded (nothing is computed again):

  - its log lines (note() / console log), each with its time from the start of the run
  - the reference pictures it used: the program's own saved frames at the moments its black box says it took a new
    reference (the rekeys counter went up, or the height lock when the phase became hold)

    python replaydata.py            fills these in for every flight in the flight log that does not have them yet
"""
import csv, glob, json, os, re, shutil, time

HERE = os.path.dirname(os.path.abspath(__file__))
CONSOLE_LOG = os.path.join(HERE, "console_last.txt")
FORCE = False


def ref_frames(out_dir):
    """[(t, frame file)] of the reference pictures, from the program's black box and its saved frames."""
    rows = list(csv.DictReader(open(os.path.join(out_dir, "log.csv"), encoding="utf-8", errors="replace")))
    files = sorted(glob.glob(os.path.join(out_dir, "frames", "*.jpg")))
    if not rows or not files:
        return []
    ft = [float(os.path.basename(f).split("_t")[1][:-4]) for f in files]
    if "sharp" in rows[0] and "rot" in rows[0]:          # manual + carpet lock: a reference each time it (re)locked
        out, last = [], None
        for r in rows:
            rid = r.get("reference_id") or ("1" if r.get("ok") not in (None, "") else "")
            if rid and rid != last and r.get("ok") == "1":
                t = float(r["t"])
                out.append((t, files[min(range(len(ft)), key=lambda k: abs(ft[k] - t))]))
                last = rid
        return out
    out, last = [], None
    for r in rows:
        key = (r.get("rekeys"), r.get("phase") == "hold")
        if key != last:
            t = float(r["t"])
            i = min(range(len(ft)), key=lambda k: abs(ft[k] - t))
            out.append((t, files[i]))
            last = key
    return out


def log_lines(start_epoch, end_epoch):
    """The console log lines (which include the program's own note() lines) between two moments, as [t, text]."""
    out = []
    day = time.strftime("%Y-%m-%d", time.localtime(start_epoch))
    for ln in open(CONSOLE_LOG, encoding="utf-8", errors="replace"):
        m = re.match(r"(\d\d:\d\d:\d\d) (.*)", ln.rstrip("\n"))
        if not m:
            continue
        ts = time.mktime(time.strptime(day + " " + m.group(1), "%Y-%m-%d %H:%M:%S"))
        if start_epoch - 2 <= ts <= end_epoch + 1:
            # the program's own time when the line says it ("at t=3.32s"), else the clock (whole seconds)
            own = re.search(r"\bt=(\d+\.\d+)\s?s", m.group(2))
            out.append([float(own.group(1)) if own else round(ts - start_epoch, 1), m.group(2)])
    return out


def timing(out_dir):
    """How often the code decided and how old / slow its picture was, from its own black box (when it records it)."""
    import statistics as st
    rows = list(csv.DictReader(open(os.path.join(out_dir, "log.csv"), encoding="utf-8", errors="replace")))
    ts = [float(r["t"]) for r in rows if r.get("t") not in (None, "")]
    if len(ts) < 3:
        return None
    gaps = sorted(b - a for a, b in zip(ts, ts[1:]) if b > a)
    pct = lambda v, q: v[min(len(v) - 1, int(q * (len(v) - 1)))]
    out = dict(decisions=len(ts), per_s=round(len(ts) / max(ts[-1] - ts[0], 0.1), 1),
               gap_med_ms=round(st.median(gaps) * 1000), gap_p90_ms=round(pct(gaps, 0.9) * 1000))
    for col, key in (("processing_duration_ms", "proc"), ("measurement_age_ms", "age")):
        v = sorted(float(r[col]) for r in rows if r.get(col) not in (None, "", "nan"))
        if v:
            out[key + "_med_ms"] = round(st.median(v)); out[key + "_p95_ms"] = round(pct(v, 0.95))
    return out


def dec_frames(entry, out_dir, dst, name):
    """Flights whose black box records frame_id / reference_id: every saved frame as results/<day>/<name>-frame-<f>,
    listed in the entry (the decisions tab maps each decision to its picture from these, also on the server)."""
    try:
        with open(os.path.join(out_dir, "log.csv"), encoding="utf-8", errors="replace") as f:
            head = f.readline()
    except OSError:
        return
    if not ("frame_id" in head and "reference_id" in head and "measurement_age_ms" in head):
        return
    fdir = os.path.join(out_dir, "frames")
    files = sorted(os.listdir(fdir)) if os.path.isdir(fdir) else []
    for fn in files:
        target = os.path.join(dst, f"{name}-frame-{fn}")
        if not os.path.exists(target):
            shutil.copy(os.path.join(fdir, fn), target)
    if files:
        entry["dec_frames"] = files


def add(entry, out_dir, dst, name, start_epoch, end_epoch):
    """Write <name>-refs/... and <name>-log.json next to the flight's video, and note them in the entry."""
    day = name[:8]
    refs = []
    for k, (t, f) in enumerate(ref_frames(out_dir)):
        fn = f"{name}-ref{k:02d}.jpg"
        shutil.copy(f, os.path.join(dst, fn))
        refs.append([round(t, 2), f"{day}/{fn}"])
    if refs:
        entry["refs"] = refs
    try:
        dec_frames(entry, out_dir, dst, name)
    except Exception:
        pass
    try:
        tm = timing(out_dir)
        if tm:
            entry["timing"] = tm
    except Exception:
        pass
    lines = log_lines(start_epoch, end_epoch)
    if lines:
        json.dump(lines, open(os.path.join(dst, name + "-log.json"), "w", encoding="utf-8"), ensure_ascii=False)
        entry["log"] = f"{day}/{name}-log.json"
    return entry


def backfill():
    path = os.path.join(HERE, "flights", "console_runs.json")
    runs = json.load(open(path, encoding="utf-8"))
    for i, e in enumerate(runs):
        fid = e.get("id") or ""
        d = os.path.join(HERE, "flights", fid)
        if not os.path.isfile(os.path.join(d, "log.csv")):
            alt = glob.glob(os.path.join(HERE, "_yaron", "*", "flights", fid, "log.csv")) if fid else []
            d = os.path.dirname(alt[0]) if alt else d
        if fid and os.path.isfile(os.path.join(d, "log.csv")) and not e.get("dec_frames"):
            try:
                dec_frames(e, d, os.path.join(HERE, "results", fid[:8]), fid)
            except Exception:
                pass
        if fid and os.path.isfile(os.path.join(d, "log.csv")) and not e.get("timing"):
            try:
                tm = timing(d)
                if tm:
                    e["timing"] = tm
            except Exception:
                pass
        if not fid or not os.path.isfile(os.path.join(d, "log.csv")) or (e.get("refs") and e.get("log") and not FORCE):
            continue
        start = time.mktime(time.strptime(e["when"], "%Y-%m-%d %H:%M:%S")) + 1.0   # the code starts 1 s after (camera only)
        nxt = runs[i + 1]["when"] if i + 1 < len(runs) else None
        end = time.mktime(time.strptime(nxt, "%Y-%m-%d %H:%M:%S")) - 1 if nxt else start + 200
        dst = os.path.join(HERE, "results", fid[:8])
        os.makedirs(dst, exist_ok=True)
        add(e, d, dst, fid, start, end)
    json.dump(runs, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return runs


if __name__ == "__main__":
    import sys
    FORCE = "--force" in sys.argv
    r = backfill()
    print(sum(1 for e in r if e.get("refs")), "flights with reference pictures,", sum(1 for e in r if e.get("log")), "with logs")
