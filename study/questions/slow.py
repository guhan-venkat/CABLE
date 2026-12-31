"""Entry 150: only EEG below 13 Hz (variant below13 of ../swap/ablate.py, key nostate), beside the stored values of fast.py (all rhythms, above 13 Hz).
    python slow.py OUT.json FAST.json ROOT=SET [ROOT=SET ...]      run it from the folder of the model"""
import json, os, sys; sys.path[:0] = [os.getcwd()]
from pathlib import Path
from cablea import *
from scipy.stats import t as tdist
less = lambda x: (lambda z: z[:, :6] - z[:, 6:] * (z[:, :6] * z[:, 6:]).mean(0))(zs(np.asarray(x, float))); F = json.load(open(sys.argv[2]))["people"]; V = {}
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return dict(mean=round(float(d.mean()), 4), low=round(float(d.mean() - h), 4), high=round(float(d.mean() + h), 4), up=int((d > 0).sum()), n=len(d))
for a in sys.argv[3:]:
    root, set_ = a.split("="); Y = {r["run"]: (r["sub"], r["Ynb"][FIRST:].astype(float)) for r in runs_of(set_, ["cf2"])}; q = {}
    for f in sorted((Path(root) / "below13").glob("*.npz")):
        z = np.load(f)
        for k in z.files:
            if k.startswith("nostate|") and k[8:] in Y: s, y = Y[k[8:]]; p = z[k].astype(float); q.setdefault(f"{set_}:{s}", []).append((corr(p, y).mean(), corr(less(p), less(y)).mean()))
    assert sum(map(len, q.values())) == len(Y), (sum(map(len, q.values())), len(Y)); V.update({u: np.mean(x, 0).tolist() for u, x in q.items()})
res = {}
for S in [""] + sorted({u.split(":")[0] for u in V}):
    U = sorted(u for u in V if u.startswith(S)); T = res[S or "both"] = {}
    for j, what in enumerate(("all", "regions")):
        b, hi, lo = (np.array([D[u][j] for u in U]) for D in (F["base"], F["above13"], V)); T[what] = dict(base=float(b.mean()), above13=float(hi.mean()), below13=float(lo.mean()), share=float(lo.mean() / b.mean()), change=ci(lo - b), slow_minus_fast=ci(lo - hi)); print(S or "both", what, f"all rhythms {b.mean():.4f} above 13 {hi.mean():.4f} below 13 {lo.mean():.4f} ({lo.mean() / b.mean():.0%})", T[what]["change"], "slow minus fast", T[what]["slow_minus_fast"])
json.dump(dict(people=V, tests=res), open(sys.argv[1], "w"))
