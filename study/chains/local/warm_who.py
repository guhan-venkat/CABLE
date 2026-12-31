"""development people: r by minute for combinations of stored predictions.   python who.py"""
import os, sys; sys.path[:0] = [os.getcwd()]
from versus import *
from itertools import product
Y = {r["run"]: zs(r["Ynb"][FIRST:].astype(float)) for r in runs_of("nb_dev17", ["cf2"])}; T = {n: (np.arange(len(y)) + 12) * 2.1 / 60 for n, y in Y.items()}
def rd(k): return {n: v for (s, n), v in read(k, Y).items()}
P = {"CABLE": rd("cable:/data/out/c/C1a_to"), "one member": rd("m01:/data/out/c/C1a_to"), "MEL": rd("fair:/data/out/c/C1a_mel2:mel2_mlp"), "MEL ridge": rd("fair:/data/out/c/C1a_mel2:mel2_ridge"), "SIREN": rd("net:/data/out/nets_pull/nets_test/siren")}
for f in sorted(Path("/data/out/warm/dev").glob("*.npz")): z = np.load(f); P[f.stem] = {n: z[n].astype(float) for n in z.files}
W = [(0, 1.5), (1.5, 3), (3, 5), (5, 10), (10, 25)]; U = sorted({person(n) for n in Y})
def show(name, Q):
    tot = [np.mean([corr(Q[n], Y[n]).mean() for n in Y if person(n) == u]) for u in U]; o = []
    for lo, hi in W: o.append(np.mean([np.mean([(zs(Q[n]) * Y[n]).mean(1)[(T[n] >= lo) & (T[n] < hi)].mean() for n in Y if person(n) == u]) for u in U]))
    print(f"{name:34s} {np.mean(tot):.4f} | " + " ".join(f"{x:.3f}" for x in o))
for k, v in P.items(): show(k, v)
z_ = lambda a: zs(np.asarray(a, float))
for a, b in (("CABLE", "MEL"), ("CABLE", "MEL ridge"), ("CABLE", "SIREN"), ("base", "g75"), ("base", "g0_75"), ("base", "g75_225"), ("g0_75", "g75_225"), ("base", "MEL ridge")):
    if a in P and b in P: show(f"{a} + {b}", {n: z_(P[a][n]) + z_(P[b][n]) for n in Y})
if all(k in P for k in ("base", "g0_75", "g75_225", "g225_75")): show("mean of four starts", {n: sum(z_(P[k][n]) for k in ("base", "g0_75", "g75_225", "g225_75")) for n in Y})
