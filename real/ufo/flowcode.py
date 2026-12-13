"""Flowchart of a run option read from its SOURCE CODE only (nothing is run, no recording).

    python flowcode.py <program>        program = a console option: ref / refa / orb / <sha of wall_hover.py>

Same form for every code: the flight function is walked statement by statement and only what touches the remote
is kept: the remote's basic blocks (takeoff flag, land flag, motors off, sticks thr/pitch/roll/yaw and the formula
each one is set to), the conditions and loops that lead to them, where the reference picture is locked, and how the
flight ends (reason = ..., break). Helpers it calls that decide sticks or the end (the controller's step, fence,
ARM gesture) get their own box. Parameters = the code's constants and its controller's defaults.
Lines are the code's own text, so the author recognizes them, and two versions can be compared line by line.
"""
import ast, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STICKS = {"roll", "pitch", "thr", "yaw"}
FLAG = {"TAKEOFF": "דגל המראה", "LAND": "דגל נחיתה", "EMERG": "כיבוי מנועים", "CALIB": "כיול"}

# what each console option runs: file, flight function, how the console calls it, what comes after it
OURS = {
    "ref": ("ref_hover.py", "fly", "fly(..., takeoff=\"program\")", None),
    "refa": ("ref_hover.py", "fly", "fly(..., takeoff=\"arm\")", None),
    "orb": ("rise10.py", "hover_flight", "hover_flight(...)", None),
}
YARON = ("wall_hover.py", "run_loop", "run_loop(...) כמו ב-main() שלו", "main")


def src_of(program):
    if program in OURS:
        return open(os.path.join(HERE, OURS[program][0]), encoding="utf-8").read()
    r = subprocess.run(["git", "show", f"{program}:real/ufo/wall_hover.py"], cwd=REPO, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError("cannot read wall_hover.py at " + program)
    return r.stdout


def U(n):
    s = ast.unparse(n)
    return s if len(s) <= 150 else s[:147] + "..."


def call_name(c):
    f = c.func
    return f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")


def call_owner(c):
    f = c.func
    return U(f.value) if isinstance(f, ast.Attribute) else ""


def remote_text(c):
    """A call that is a remote command -> words, else None."""
    n, owner = call_name(c), call_owner(c)
    if n == "press" and c.args:
        flag = U(c.args[0]).split(".")[-1]
        secs = U(c.args[1]) if len(c.args) > 1 else ""
        return f"שלט: {FLAG.get(flag, flag)} ({secs} ש')"
    if n == "emergency":
        return "שלט: כיבוי מנועים"
    if n == "land_and_stop":
        return "שלט: נחיתה (דגל נחיתה 1 ש', גז 0 עוד 2.5 ש', כיבוי מנועים)"
    if n == "update" and owner.endswith("sticks"):
        return "שלט: " + ", ".join(f"{k.arg} = {U(k.value)}" for k in c.keywords)
    return None


class Flow:
    def __init__(self, tree, src):
        self.tree, self.src = tree, src
        self.funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.helpers = []                                   # helper functions to show in their own box

    def wants(self, node):
        """Keep a statement if it, or anything inside it, touches the remote or the flight's decisions."""
        for n in ast.walk(node):
            if isinstance(n, ast.Call):
                if remote_text(n) or call_name(n) in ("lock", "arm_motors", "fence", "step", "die") or self.helper(n):
                    return True
            if isinstance(n, (ast.Break, ast.Return)):
                return True
            if isinstance(n, (ast.Assign, ast.AugAssign)):
                tg = n.targets if isinstance(n, ast.Assign) else [n.target]
                for t in tg:
                    names = {x.id for x in ast.walk(t) if isinstance(x, ast.Name)}
                    if names & (STICKS | {"reason", "alt_locked", "lifted", "locked", "phase", "end", "ramp", "hover_thr"}):
                        return True
        return False

    def helper(self, c):
        """A call to a function of this code that decides sticks or the end."""
        n = call_name(c)
        if n in self.funcs and n not in ("note", "log", "die", "wait_frame", "save_flow_frame", "save_reference_frame") \
                and n not in [h.name for h in self.helpers] and n != self.cur:
            f = self.funcs[n]
            sticks = any(isinstance(x, ast.Assign) and {y.id for y in ast.walk(x.targets[0]) if isinstance(y, ast.Name)} & STICKS
                         for x in ast.walk(f))
            remote = any(isinstance(x, ast.Call) and remote_text(x) for x in ast.walk(f))
            ends = any(isinstance(x, ast.Return) and (isinstance(x.value, ast.JoinedStr) or
                       (isinstance(x.value, ast.Constant) and isinstance(x.value.value, str))) for x in ast.walk(f))
            if any(w in n for w in ("git", "push", "save", "share", "upload")):
                return None
            if sticks or remote or ends:
                return f
        return None

    def stmt(self, s):
        """-> list of {t, kids} for one statement (empty if it does not matter)."""
        if not self.wants(s):
            return []
        if isinstance(s, ast.If):
            node = dict(t="אם " + U(s.test) + ":", kids=self.block(s.body))
            out = [node]
            if s.orelse:
                if len(s.orelse) == 1 and isinstance(s.orelse[0], ast.If) and self.wants(s.orelse[0]):
                    nxt = self.stmt(s.orelse[0])
                    if nxt:
                        nxt[0]["t"] = "אחרת " + nxt[0]["t"]
                    out += nxt
                else:
                    els = self.block(s.orelse)
                    if els:
                        out.append(dict(t="אחרת:", kids=els))
            return out
        if isinstance(s, ast.While):
            return [dict(t="חוזר על זה כל עוד " + U(s.test) + ":", kids=self.block(s.body), loop=True)]
        if isinstance(s, ast.For):
            return [dict(t="לכל " + U(s.target) + " ב-" + U(s.iter) + ":", kids=self.block(s.body), loop=True)]
        if isinstance(s, (ast.With, ast.Try)):
            body = s.body + (sum((h.body for h in s.handlers), []) if isinstance(s, ast.Try) else []) + \
                (s.finalbody if isinstance(s, ast.Try) else [])
            return self.block(body)
        if isinstance(s, ast.Break):
            return [dict(t="יוצא מהלולאה", kids=[])]
        if isinstance(s, ast.Return):
            return [dict(t="מחזיר " + U(s.value) if s.value is not None else "חוזר", kids=[])]
        out = []
        for c in [n for n in ast.walk(s) if isinstance(n, ast.Call)]:
            r = remote_text(c)
            if r:
                out.append(dict(t=r, kids=[], remote=True))
            elif call_name(c) == "lock":
                out.append(dict(t="נועל ייחוס: " + U(c), kids=[]))
            elif call_name(c) == "arm_motors":
                out.append(dict(t="ARM: " + U(c), kids=[], remote=True))
            else:
                h = self.helper(c)
                if h is not None:
                    self.helpers.append(h)
        if isinstance(s, (ast.Assign, ast.AugAssign)) and not any(o.get("remote") or o["t"].startswith("נועל ייחוס") for o in out):
            out.insert(0, dict(t=U(s), kids=[]))
        return out

    def block(self, body):
        out = []
        for s in body:
            out += self.stmt(s)
        return out

    def func(self, name):
        self.cur = name
        f = self.funcs[name]
        return self.block(f.body)


def params(tree, src):
    """Module constants (NAME = number / tuple) and the controller's default arguments."""
    out = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in n.targets):
            try:
                v = ast.literal_eval(n.value)
            except Exception:
                continue
            if isinstance(v, (int, float, tuple)) and not isinstance(v, bool):
                out.append(f"{', '.join(t.id for t in n.targets)} = {U(n.value)}")
    for c in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        init = next((f for f in c.body if isinstance(f, ast.FunctionDef) and f.name == "__init__"), None)
        if init and any(isinstance(f, ast.FunctionDef) and f.name == "step" for f in c.body):
            a = init.args
            for arg, d in zip(a.args[len(a.args) - len(a.defaults):], a.defaults):
                out.append(f"{c.name}.{arg.arg} = {U(d)}")
    for c in [n for n in ast.walk(tree) if isinstance(n, ast.Call) and call_name(n) == "arg" and len(n.args) >= 2]:
        if isinstance(c.args[0], ast.Constant) and str(c.args[0].value).startswith("--"):
            out.append(f"{c.args[0].value} (ברירת מחדל) = {U(c.args[1])}")
    return out


def helper_box(fl, f):
    """A helper: its decisions and the stick formulas / returns, same walk."""
    fl.cur = f.name
    lines = fl.block(f.body)
    if not lines:                                           # e.g. a controller step: show its formulas
        for s in ast.walk(f):
            if isinstance(s, ast.Assign) and {x.id for x in ast.walk(s.targets[0]) if isinstance(x, ast.Name)} & STICKS:
                lines.append(dict(t=U(s), kids=[]))
    return dict(kind="helper", title=f.name, time="פונקציה", tree=lines)


def build(program):
    src = src_of(program)
    tree = ast.parse(src)
    fname, func, how, after = OURS.get(program, YARON)
    fl = Flow(tree, src)
    blocks = [dict(kind="infra", title="לפני", time="האתר", tree=[dict(t="האתר מצלם שנייה, הרחפן כבוי, ואז קורא ל-" + how, kids=[])])]
    blocks.append(dict(kind="code", title=func, time=fname, tree=fl.func(func)))
    seen = set()
    i = 0
    while i < len(fl.helpers):                               # helpers, and helpers they call (each once)
        h = fl.helpers[i]; i += 1
        if h.name in seen:
            continue
        seen.add(h.name)
        blocks.append(helper_box(fl, h))
    if after == "main":
        blocks.append(dict(kind="infra", title="אחרי הקוד", time="האתר",
                           tree=[dict(t="כמו main() שלו אחרי run_loop: drone.land_and_stop()", kids=[]),
                                 dict(t="שלט: דגל נחיתה 1 ש', גז 0 עוד 2.5 ש', כיבוי מנועים", kids=[], remote=True)]))
    blocks.insert(1, dict(kind="params", title="פרמטרים", time=fname, tree=[dict(t=p, kids=[]) for p in params(tree, src)]))
    return dict(program=program, file=fname, func=func, blocks=blocks, source="code")


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), ensure_ascii=False, indent=1))
