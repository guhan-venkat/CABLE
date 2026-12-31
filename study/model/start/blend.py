"""development people: blends of stored predictions of dev2.py with each other and with the networks, whole run and by minute.   python blend.py DIR"""
import os, sys; sys.path[:0] = [os.getcwd()]
from versus import *
from itertools import combinations
R = runs_of("nb_dev17", ["cf2"]); Y = {r["run"]: zs(r["Ynb"][FIRST:].astype(float)) for r in R}; T = {n: (np.arange(len(y)) + 12) * 2.1 / 60 for n, y in Y.items()}
def rd(k): return {n: zs(np.asarray(v, float)) for (s, n), v in read(k, Y).items()}
P = {"CABLE": rd("cable:/data/out/c/C1a_to"), "MEL": rd("fair:/data/out/c/C1a_mel2:mel2_mlp"), "MELridge": rd("fair:/data/out/c/C1a_mel2:mel2_ridge"), "SIREN": rd("net:/data/out/nets_pull/nets_test/siren"), "SPaRCNet": rd("net:/data/out/nets_pull/nets_test/sparcnet")}
for f in sorted(Path(sys.argv[1]).glob("*.npz")): z = np.load(f); P[f.stem] = {n: zs(z[n].astype(float)) for n in z.files}
W = [(0, 1.5), (1.5, 3), (3, 5), (5, 10), (10, 25)]; U = sorted({person(n) for n in Y}); by = {u: [n for n in Y if person(n) == u] for u in U}
def score(Q): return np.array([np.mean([corr(Q[n], Y[n]).mean() for n in by[u]]) for u in U]), [np.mean([np.mean([(zs(Q[n]) * Y[n]).mean(1)[(T[n] >= lo) & (T[n] < hi)].mean() for n in by[u]]) for u in U]) for lo, hi in W]
base = score(P["base"])[0] if "base" in P else score(P["CABLE"])[0]
def show(k, Q): r, m = score(Q); d = r - base; h = tdist.ppf(.975, 16) * d.std(ddof=1) / np.sqrt(17); print(f"{k:44s} {r.mean():.4f} | " + " ".join(f"{x:.3f}" for x in m) + f" | {d.mean():+.4f}±{h:.4f} {(d > 0).sum()}/17"); return r.mean()
for k, v in P.items(): show(k, v)
mine = [k for k in P if k not in ("CABLE", "MEL", "MELridge", "SIREN", "SPaRCNet")]; print("--- pairs"); o = []
for a, b in combinations(mine + ["MEL", "SIREN", "MELridge"], 2):
    Q = {n: P[a][n] + P[b][n] for n in Y}; o.append((score(Q)[0].mean(), a, b))
for m, a, b in sorted(o, reverse=True)[:14]: show(f"{a} + {b}", {n: P[a][n] + P[b][n] for n in Y})
