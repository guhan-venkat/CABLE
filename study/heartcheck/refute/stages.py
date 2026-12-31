"""ds003768 at rest (development set): the gain in volumes scored as awake by the authors of the data, in scans that are awake from start to end, and in light sleep. Also r of the heart alone."""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from base import *
import numpy as np
s = setup("rest"); import cablea as c, heart as h
runs = c.runs_of("C3", ["cf2"]); of = {r["run"]: r for r in runs}; T, AL = {}, {}
for f in sorted(Path(s["d1"]).glob("c3_*.npz")):
    a, b = np.load(Path(s["d0"]) / f.name), np.load(f)
    for k in b.files:
        if k.startswith("ens|"): T[k[4:]] = (a[k].astype(float), b[k].astype(float))
for f in sorted(Path(s["alone"]).glob("*.npz")): z = np.load(f); AL.update({k[4:]: z[k].astype(float) for k in z.files if k.startswith("ens|")})
def stage(n):
    q, k = n.split("-scan"); f = Path(f"/data/stages/sub-{int(q[3:]):02d}-sleep-stage.tsv")
    if not f.exists(): return None
    L = [l.split("\t") for l in f.read_text().splitlines()[1:]]; d = {float(x[1]): x[2].strip() for x in L if x[0] == f"task-rest_run-{int(k)}"}; r = of[n]; v = (np.arange(c.FIRST, len(r["Ynb"])) + .5) * r["tr"]; return np.array([d.get(30. * int(t // 30), "?") for t in v])
score = lambda P, Y: c.corr(P, Y).mean()
def people(f):
    o = {}
    for n in T:
        v = f(n)
        if v is not None and np.isfinite(v): o.setdefault(of[n]["sub"], []).append(v)
    return np.array([np.mean(o[u]) for u in sorted(o)])
Y = {n: of[n]["Ynb"][c.FIRST:].astype(float) for n in T}; S = {n: stage(n) for n in T}; print("scans", len(T), "with stages", sum(x is not None for x in S.values()), "share of volumes by stage", {k: round(float(np.mean(np.concatenate([x == k for x in S.values() if x is not None]))), 3) for k in sorted(set(np.concatenate([x for x in S.values() if x is not None])))})
g = lambda m: (lambda n: None if S[n] is None or (q := m(S[n])).sum() < 40 else score(T[n][1][q], Y[n][q]) - score(T[n][0][q], Y[n][q])); b0 = lambda m: (lambda n: None if S[n] is None or (q := m(S[n])).sum() < 40 else score(T[n][0][q], Y[n][q])); R = {}
for lab, m in (("all volumes", lambda x: np.ones(len(x), bool)), ("volumes scored awake", lambda x: x == "W"), ("scans awake from start to end", lambda x: np.ones(len(x), bool) if (x == "W").all() else np.zeros(len(x), bool)), ("volumes in light sleep (N1, N2)", lambda x: np.isin(x, ["1", "2", "N1", "N2"]))): v = people(g(m)); R[lab] = tint(v); print(f"{lab:34s} gain {show(v)} | without heart {people(b0(m)).mean():.3f}")
print("heart alone, ds003768 rest:", show(people(lambda n: score(AL[n], Y[n]) if n in AL else None))); R["heart alone"] = tint(people(lambda n: score(AL[n], Y[n]) if n in AL else None)); (OUT / "stages_rest.json").write_text(json.dumps(R)); print("STAGES_DONE")
