"""Released split of UnEBOLT, 64 regions: the full CABLE and its first member with and without the alertness term, by scan; first check: `ens` must give .5235.
    TARGETS=65 python first65.py HELD65_DIR UNE_GATE.npz"""
import os, sys; os.environ["TARGETS"] = "65"
import numpy as np
from cablea import EV, FIRST, runs_of, zs
corr = lambda a, b: (zs(a) * zs(b)).mean(0)
z = np.load(sys.argv[1] + "/held5.npz"); keys = sorted({k.split("|")[0] for k in z.files}); print(keys)
runs = {r["run"]: r for r in runs_of("nb_held", ["cf2"])}; print(len(runs), sorted(runs))
for k in keys:
    q = {}
    for f in z.files:
        a = f.split("|")
        if a[0] != k or a[1] not in runs: continue
        y = runs[a[1]]["Ynb"][FIRST:].astype(float); p = z[f].astype(float)
        if p.ndim != 2 or p.shape[1] != 65: continue
        q[a[1]] = corr(p[-len(y):], y)[:64].mean()
    if q: print(f"{k:10s} by scan " + " ".join(f"{q[r]:.3f}" for r in sorted(q)) + f"   mean over scans {np.mean(list(q.values())):.4f}")
