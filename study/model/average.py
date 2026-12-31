"""Does a network hold anything that CABLE lacks? Averages of the first model with each other one (z-scored in the scan, weights .65 and .35 as fixed in part C, and equal weights), and with all others together (half the weight on the first).
    python average.py SET OUT.json NAME=KIND:PATH ...        kinds as in versus.py"""
import os, sys; sys.path[:0] = [os.getcwd()]
from versus import *
set_, out = sys.argv[1:3]; Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of(set_, ["cf2"])}; M = {a.split("=", 1)[0]: {n: zs(p) for (_, n), p in read(a.split("=", 1)[1], Y).items()} for a in sys.argv[3:]}
ids = sorted(set.intersection(*[set(m) for m in M.values()])); U = sorted({person(n) for n in ids}); ci = lambda d: tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); a = next(iter(M)); other = [m for m in M if m != a]
def score(P): return np.array([np.mean([corr(P[n], Y[n]) for n in ids if person(n) == u], 0) for u in U]).mean(1)
base = score(M[a]); J = dict(set=set_, people=U, first=a, r={a: base.tolist()}); print(set_, len(U), "people,", len(ids), "scans;", a, round(base.mean(), 4))
mix = {f".65 {a} + .35 {m}": {n: .65 * M[a][n] + .35 * M[m][n] for n in ids} for m in other} | {f"{a} + {m}": {n: M[a][n] + M[m][n] for n in ids} for m in other} | {"half the others": {n: M[a][n] + sum(M[m][n] for m in other) / len(other) for n in ids}, "the others alone": {n: sum(M[m][n] for m in other) for n in ids}}
for k, P in mix.items(): r = score(P); d = r - base; J["r"][k] = r.tolist(); print(f"  {k:28s} {r.mean():.4f}, minus {a} {d.mean():+.4f} [{d.mean() - ci(d):+.4f}, {d.mean() + ci(d):+.4f}] p {flip(d):.4f} {(d > 0).sum()}/{len(d)}")
json.dump(J, open(out, "w"))
