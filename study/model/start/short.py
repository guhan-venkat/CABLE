"""development people: r over the first minutes only, as if the run had ended there (all predictions are causal)"""
import os, sys; sys.path[:0] = [os.getcwd()]
from versus import *
Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of("nb_dev17", ["cf2"])}
def rd(k): return {n: v for (s, n), v in read(k, Y).items()}
P = {"CABLE": rd("cable:/data/out/c/C1a_to"), "one member": rd("m01:/data/out/c/C1a_to"), "MEL": rd("fair:/data/out/c/C1a_mel2:mel2_mlp"), "SIREN": rd("net:/data/out/nets_pull/nets_test/siren"), "SPaRCNet": rd("net:/data/out/nets_pull/nets_test/sparcnet")}
for f in sorted(Path("/data/out/warm/dev").glob("*.npz")): z = np.load(f); P[f.stem] = {n: z[n].astype(float) for n in z.files}
U = sorted({person(n) for n in Y}); E = [int(round(m * 60 / 2.1)) - 12 for m in (4, 6, 10, 21)]; z_ = lambda a: zs(np.asarray(a, float))
P["CABLE + MEL"] = {n: z_(P["CABLE"][n]) + z_(P["MEL"][n]) for n in Y}; R = {}
for k, v in P.items(): R[k] = np.array([[np.mean([corr(v[n][:e], Y[n][:e]).mean() for n in Y if person(n) == u]) for u in U] for e in E])
print("r over the first 4, 6, 10 and all 20 minutes; difference to `base`")
for k, v in R.items():
    d = v - R["base"]; h = tdist.ppf(.975, 16) * d.std(1, ddof=1) / np.sqrt(17); print(f"{k:14s} " + " ".join(f"{x:.3f}" for x in v.mean(1)) + "   " + " ".join(f"{a:+.3f}±{b:.3f}" for a, b in zip(d.mean(1), h)))
