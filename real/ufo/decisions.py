"""Every decision of a flight, with the picture it was measured on and the reference picture it was compared with.

Only flights whose black box records it (Yaron's code from 7f94b990): frame_id, measurement_age_ms, reference_id,
reason_for_reference_change, ... Nothing is computed again; the pictures are the flight's own saved frames:
  - measured picture: taken measurement_age_ms before the decision -> the saved frame nearest that moment
  - reference picture: the measured picture of the first decision that used this reference_id
"""
import bisect, csv, glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
NEEDED = ("frame_id", "reference_id", "measurement_age_ms")


def has_decisions(csv_path):
    try:
        with open(csv_path, encoding="utf-8", errors="replace") as f:
            head = f.readline()
        return all(k in head for k in NEEDED)
    except OSError:
        return False


def runs(load_runs):
    """The flights that have the per-decision log, newest first."""
    out = []
    for r in reversed(load_runs()):
        if r.get("csv") and has_decisions(os.path.join(HERE, "results", *r["csv"].split("/"))):
            out.append(dict(id=r["id"], when=r.get("when"), program=r.get("program"), commit=r.get("commit"),
                            label=r.get("label"), result=r.get("result"), csv=r["csv"]))
    return out


def data(run):
    """-> {rows: [...], frames: [names], refs: {reference_id: frame name}} for one flight."""
    day, name = run["csv"].split("/")[0], os.path.basename(run["csv"])[:-4]
    rows = list(csv.DictReader(open(os.path.join(HERE, "results", *run["csv"].split("/")), encoding="utf-8", errors="replace")))
    fdir = os.path.join(HERE, "results", day, name + "-frames")
    files = sorted(os.listdir(fdir)) if os.path.isdir(fdir) else []
    ftimes = [float(f.split("_t")[1][:-4]) for f in files]

    def nearest(t):
        if not files:
            return None
        i = bisect.bisect_left(ftimes, t)
        cand = [j for j in (i - 1, i) if 0 <= j < len(files)]
        j = min(cand, key=lambda k: abs(ftimes[k] - t))
        return files[j]

    def num(v, d=None):
        try:
            return float(v)
        except (TypeError, ValueError):
            return d

    out, ref_frame = [], {}
    for k, r in enumerate(rows):
        t, age = num(r.get("t"), 0.0), num(r.get("measurement_age_ms"), 0.0)
        cap = t - age / 1000.0                              # when the measured picture was taken (flight time)
        fr = nearest(cap)
        rid = r.get("reference_id", "")
        if rid not in ref_frame and r.get("measurement_valid") in ("1", "True", "true"):
            ref_frame[rid] = fr                             # first decision on this reference = its picture
        out.append(dict(i=k, t=r.get("t"), frame_id=r.get("frame_id"), age_ms=r.get("measurement_age_ms"),
                        proc_ms=r.get("processing_duration_ms"), ref=rid, ref_age_ms=r.get("reference_age_ms"),
                        ref_reason=r.get("reason_for_reference_change"), state=r.get("tracking_state"),
                        valid=r.get("measurement_valid"), method=r.get("match_method"), inliers=r.get("inlier_count"),
                        phase=r.get("phase"), x=r.get("x"), y=r.get("y"), s=r.get("s"),
                        roll=r.get("roll"), pitch=r.get("pitch"), thr=r.get("thr"),
                        state_reason=r.get("reason_for_state_transition"), frame=fr, capture_t=round(cap, 3)))
    return dict(id=run["id"], frames_dir=f"{day}/{name}-frames", rows=out, refs=ref_frame)
