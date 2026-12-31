"""Where is SIREN as good as CABLE in NATVIEW? by minute of the run, by kind of run, by order in the day, by person"""
import os, sys, json; sys.path[:0] = [os.getcwd()]
from versus import *
from scipy.stats import spearmanr
SET = sys.argv[1]; R = runs_of(SET, ["cf2"]); Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in R}; TR = {r["run"]: r["tr"] for r in R}
K = dict(a.split("=", 1) for a in sys.argv[2:]); P = {n: {k[1]: v for k, v in read(k_, Y).items()} for n, k_ in K.items()}; names = sorted(set.intersection(*[set(v) for v in P.values()])); ppl = sorted({person(n) for n in names}); print(SET, len(ppl), "people", len(names), "runs; volumes per run", sorted({len(Y[n]) for n in names})[:3], "...", max(len(Y[n]) for n in names))
def ci(d): d = np.asarray(d, float); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] {int((d>0).sum())}/{len(d)}"
r = {m: {n: corr(P[m][n], Y[n]).mean() for n in names} for m in P}
kind = lambda n: "short (<150 volumes)" if len(Y[n]) < 150 else "long"
for k in sorted({kind(n) for n in names}):
    U = sorted({person(n) for n in names if kind(n) == k}); v = {m: np.array([np.mean([r[m][n] for n in names if kind(n) == k and person(n) == u]) for u in U]) for m in P}; print(f"{k}: {len(U)} people | " + " ".join(f"{m} {x.mean():.3f}" for m, x in v.items()) + " | first minus others: " + " ; ".join(f"{m} {ci(v[list(P)[0]] - x)}" for m, x in list(v.items())[1:]))
# by part of the run: share of r earned per volume (product of z-scores) in each window of minutes
W = [(0, 1.5), (1.5, 3), (3, 5), (5, 7.5), (7.5, 10), (10, 25)]; L = [n for n in names if len(Y[n]) >= 150]
C = {m: {n: (zs(P[m][n]) * zs(Y[n])).mean(1) for n in L} for m in P}
for lo, hi in W:
    q = {m: {} for m in P}
    for n in L:
        t = (np.arange(len(Y[n])) + 12) * TR[n] / 60; s = (t >= lo) & (t < hi)
        if s.sum() >= 15:
            for m in P: q[m].setdefault(person(n), []).append(C[m][n][s].mean())
    U = sorted(q[list(P)[0]])
    if len(U) < 8: continue
    v = {m: np.array([np.mean(q[m][u]) for u in U]) for m in P}; print(f"minute {lo}-{hi}: {len(U)} people | " + " ".join(f"{m} {x.mean():.3f}" for m, x in v.items()) + " | " + " ; ".join(f"minus {m} {ci(v[list(P)[0]] - x)}" for m, x in list(v.items())[1:]))
# by order of the run in the folder of a person
o = {n: sorted([k for k in names if person(k) == person(n)]).index(n) for n in names}
for a, b in ((0, 1), (1, 3), (3, 6), (6, 12)):
    S = [n for n in names if a <= o[n] < b]; U = sorted({person(n) for n in S})
    if len(U) < 8: continue
    v = {m: np.array([np.mean([r[m][n] for n in S if person(n) == u]) for u in U]) for m in P}; print(f"runs {a}-{b-1} of a person: {len(U)} people | " + " ".join(f"{m} {x.mean():.3f}" for m, x in v.items()) + " | " + " ; ".join(f"minus {m} {ci(v[list(P)[0]] - x)}" for m, x in list(v.items())[1:]))
