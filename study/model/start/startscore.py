"""r in the whole run, by minute, and over the first minutes only.   python startscore.py SET NAME=DIR ...      first = reference; key KEY (default m01)"""
import os, sys; sys.path[:0] = [os.getcwd()]
from versus import *
S = sys.argv[1]; K = os.environ.get("KEY", "m01"); R = runs_of(S, ["cf2"]); Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in R}; TR = {r["run"]: r["tr"] for r in R}; P = {}
for a in sys.argv[2:]:
    n, d = a.split("="); q = {}
    for f in sorted(Path(d).glob("*.npz")): z = np.load(f); q |= {k.split("|")[1]: z[k].astype(float) for k in z.files if k.startswith(K + "|")}
    if set(q) == set(Y): P[n] = q
    else: print(n, len(q), "of", len(Y), "runs, left out")
U = sorted({person(n) for n in Y}); L = max(len(y) for y in Y.values()); by = {u: [n for n in Y if person(n) == u] for u in U}; E = [m for m in (3, 4, 6, 10) if m * 60 / 2.1 - 12 < L - 10] + [99]; W = [w for w in ((0, 1.5), (1.5, 3), (3, 5), (5, 10), (10, 25)) if w[0] * 60 / 2.1 < L]
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+.4f}±{h:.4f} {int((d>0).sum())}/{len(d)}"
r = {k: np.array([[np.mean([corr(v[n][:max(8, int(m * 60 / TR[n]) - 12)], Y[n][:max(8, int(m * 60 / TR[n]) - 12)]).mean() for n in by[u]]) for u in U] for m in E]) for k, v in P.items()}; ref = r[list(P)[0]]; print(S, len(U), "people", len(Y), "runs | r over the first", E, "minutes (99: whole run); by minute", W)
for k, v in P.items():
    c = {n: (zs(v[n]) * zs(Y[n])).mean(1) for n in Y}; t = {n: (np.arange(len(Y[n])) + 12) * TR[n] / 60 for n in Y}; m = [np.nanmean([np.nanmean([c[n][(t[n] >= lo) & (t[n] < hi)].mean() if ((t[n] >= lo) & (t[n] < hi)).sum() > 8 else np.nan for n in by[u]]) for u in U]) for lo, hi in W]
    print(f"{k:12s} " + " ".join(f"{x:.4f}" for x in r[k].mean(1)) + " | " + " ".join(f"{x:.3f}" for x in m) + ("" if k == list(P)[0] else " | " + " ; ".join(ci(a - b) for a, b in zip(r[k], ref))))
