"""The scan over single delays (onelag.py) with the pulse rate in place of the EEG: r of one course at one delay in left-out people, and the sign of its weight for the global signal."""
import numpy as np
from engine import *
N = np.load("/data/rev/nuis.npz"); people = sorted({who(r) for r in RUNS}); Y = {r: std(Y0[r]) for r in RUNS}
def X_(r, d):
    n = len(Y0[r]) + 12; x = N[f"hr|{r}"].astype(float); x = np.r_[x, np.full(max(0, n - len(x)), x[-1])][:n]; t = np.arange(n) * 2.1; C = np.c_[np.ones(n), t / t[-1]]; x = x - C @ np.linalg.lstsq(C, x, rcond=None)[0]; x = np.clip(x / x.std(), -4, 4); X = np.interp(t[12:] - d, t, x, left=0, right=0)[:, None]; return X - X.mean(0)
for d in np.arange(-6, 18.1, 1.):
    X = {r: X_(r, d) for r in RUNS}; T = {q: (sum(X[r].T @ X[r] for r in RUNS if who(r) == q), sum(X[r].T @ Y[r] for r in RUNS if who(r) == q)) for q in people}; A, b = sum(T[q][0] for q in people), sum(T[q][1] for q in people); v = {0: [], 1: []}
    for p in TESTED:
        w = (b - T[p][1]) / (A - T[p][0] + 100)
        for k in (0, 1): v[k].append(np.mean([r7(X[r] @ w, Y[r]) for r in day_of(p, k)]))
    print(f"pulse rate {d:+5.1f} s before the volume: r day 1 {np.mean(v[0]):+.3f}  day 2 {np.mean(v[1]):+.3f}   weight for the global signal {(b / A)[0, -1]:+.3f}", flush=True)
