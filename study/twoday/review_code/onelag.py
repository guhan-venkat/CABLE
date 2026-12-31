"""EEG lead by EEG lead: the simple features read at ONE delay only (bump of SD 1 s), population ridge on the other people, r on the left-out person. The delay with the highest r is the delay of the fMRI response as this data set's clock sees it.
python onelag.py"""
import numpy as np
from engine import *
import simple as M
people = sorted({who(r) for r in RUNS}); Y = {r: std(Y0[r]) for r in RUNS}; I = np.eye(40)
def X_(r, d): n = len(Y0[r]); tv = np.arange(12, 12 + n) * 2.1 + 1.05; tb = np.arange(len(M.FE[r])) * .8 + .8 - 1.0; W = np.exp(-.5 * ((tv[:, None] - d - tb[None]) / 1.) ** 2); X = W @ M.FE[r] / (W.sum(1, keepdims=True) + 1e-9); return X - X.mean(0)      # volumes are acquired around k TR + TR / 2 (slices were moved to the middle)
res = {}
for d in np.arange(-6, 18.1, 1.):
    X = {r: X_(r, d) for r in RUNS}; T = {q: (sum(X[r].T @ X[r] for r in RUNS if who(r) == q), sum(X[r].T @ Y[r] for r in RUNS if who(r) == q)) for q in people}; A, b = sum(T[q][0] for q in people), sum(T[q][1] for q in people); v = {}
    for p in TESTED:
        w = np.linalg.solve(A - T[p][0] + 1000 * I, b - T[p][1])
        for k in (0, 1): v.setdefault(k, []).append(np.mean([r7(X[r] @ w, Y[r]) for r in day_of(p, k)])); v.setdefault(("rest", k), []).append(np.nanmean([r7(X[r] @ w, Y[r]) for r in day_of(p, k) if task(r) == "rest"] or [np.nan]))
    res[d] = [np.nanmean(v[0]), np.nanmean(v[1]), np.nanmean(v["rest", 0]), np.nanmean(v["rest", 1])]; print(f"EEG {d:+5.1f} s before the middle of the volume: r day 1 {res[d][0]:.3f}  day 2 {res[d][1]:.3f}   rest day 1 {res[d][2]:.3f}  day 2 {res[d][3]:.3f}", flush=True)
