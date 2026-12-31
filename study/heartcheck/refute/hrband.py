"""From which part of the EEG does a model read the heart rate in new people? Power in 2 Hz bands (family cf2, one member's recipe), all bands, below 9 Hz (where what is left of the pulse artifact would sit) and above 9 Hz.
Targets: the seven fMRI signals and the heart rate at the newest bin.   python hrband.py held|nat|ucl"""
import os, sys; os.environ["OPENBLAS_NUM_THREADS"] = os.environ.get("RT", "3"); os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"]; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from base import *
import time
name = sys.argv[1]; s = setup(name); import numpy as np, cablea as c, heart as h
from scipy.linalg import cho_factor, cho_solve
t0 = time.time(); runs = c.runs_of(s["set"], ["cf2"]); HR = [h.rows(r)[:, :2] for r in runs]; A = [c.alertness(r) for r in runs]; VR = [c.vols(r) for r in runs]; Bl = c.lag_basis(); subs = [r["sub"] for r in runs]; n = [int(r["valid"].sum()) for r in runs]; full = [r["cf2"].copy() for r in runs]; Y7 = [r["Ynb"][c.FIRST:].astype(float) for r in runs]; Y = [np.c_[c.zs(y), c.zs(HR[i][VR[i][1]])] for i, y in enumerate(Y7)]
[r.pop(k, None) for r in runs for k in ("abs", "Yraw")]; R = {}
for lab, bands in (("all bands", range(22)), ("1 to 9 Hz", range(0, 4)), ("9 to 45 Hz", range(4, 22))):
    col = np.concatenate([22 * ch + np.array(list(bands)) for ch in range(26)]); F = []
    for r, x in zip(runs, full): r["cf2"] = x[:, col]; F.append(c.b9lib.featurize(r, c.MEM["m11"]).astype(np.float64))
    mm = [f[r["valid"]].sum(0) for f, r in zip(F, runs)]; P = {}
    for k, (tr, te) in c.splits_of(s["set"], runs, "tv").items():
        if not (Path(s["d1"]) / f"{k}.npz").exists(): continue
        G, _ = c.design(F, runs, n, mm, A, VR, tr, te, Bl); L, C = np.eye(G[tr[0]].shape[1]), 0.; lam = 3000.
        for q in sorted({subs[i] for i in tr}):
            ii = [i for i in tr if subs[i] == q]; X = np.concatenate([G[i] - G[i].mean(0) for i in ii]); S = X.T @ X; b = X.T @ np.concatenate([Y[i] for i in ii]); M = .3 * S; M[np.diag_indices(len(M))] += lam; cf = cho_factor(M, lower=True, check_finite=False); L += cho_solve(cf, S, check_finite=False); C = C + cho_solve(cf, b, check_finite=False)
        w = np.linalg.solve(L, C); P.update({i: G[i] @ w for i in te})
    o = {}; [o.setdefault(subs[i], []).append((c.corr(P[i][:, :7], Y7[i]).mean(), c.corr(P[i][:, 7:8], Y[i][:, 7:8])[0], c.corr(P[i][:, 6:7], Y7[i][:, 6:7])[0])) for i in P]; v = np.array([np.mean(o[u], 0) for u in sorted(o)]); R[lab] = dict(fmri=tint(v[:, 0]), rate=tint(v[:, 1])); print(f"{name} {lab:12s} fMRI {show(v[:, 0])} | heart rate {show(v[:, 1])} | {time.time()-t0:.0f}s", flush=True)
(OUT / f"hrband_{name}.json").write_text(json.dumps(R)); print("HRBAND_DONE")
