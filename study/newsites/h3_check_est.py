"""End to end check of the H3 export: CABLE's linear estimator fitted again on the exported scores (cablea.prior_z, cablea.lagged, swap.linear) for one split, against the predictions of ../lodo/lodo.py.
    EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds python h3_check_est.py LODO_RUN OUT SPLIT          (hub, one process)"""
import os, sys; from pathlib import Path
import numpy as np
sys.path[:0] = [os.environ.get("LODO", "/data/code/lodo"), os.environ.get("MODEL", "/data/code/model14"), os.environ.get("SWAP", "/data/code/swap")]
from cablea import prior_z, lagged, lag_basis
import lodo, swap
HOME = dict(nb="nb", rest="c3", dg="dg", ucl="ucl", nat="nat")
run, out, s = sys.argv[1], Path(sys.argv[2]), sys.argv[3]; I = lodo.Inputs(run, "maps", ["nb", "rest", "dg", "ucl", "nat"]); tr, va, te = lodo.splits(I, "lodo")[s]; Bl = lag_basis()
S = {i: np.load(out / "maps" / s / "m01" / HOME[I.set[i]] / f"{I.runs[i][1]}.npz") for i in tr + te}
v = np.concatenate([S[i]["X"][S[i]["valid"]] for i in tr]).astype(np.float64); lam = v.var(0); mu = v.mean(0); print("mean of the exported scores over the training rows, largest", float(np.abs(mu).max()), flush=True)
X = {i: lagged(prior_z(S[i]["X"].astype(np.float64), lam), lam, I.M[i]["row"], Bl) for i in tr + te}; P, info = swap.linear(X, I.Y, I.sub, tr, te, swap.LAMS["maps"], .3); L = np.load(Path(run) / "pred/lodo/maps_est" / f"{s}.npz")
d = max(float(np.abs(P[i] - L[I.name[i]]).max()) for i in te); r = min(float(np.min([np.corrcoef(P[i][:, j], L[I.name[i]][:, j])[0, 1] for j in range(7)])) for i in te)
print(f"{s}: refit on the exported scores against lodo.py: penalty {info['lam']}, largest difference {d:.2e} (predictions have SD {np.std(np.concatenate([L[I.name[i]] for i in te])):.3f}), smallest r between them {r:.7f}, {len(te)} scans")
