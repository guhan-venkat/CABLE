"""The heart alone picks the smallest penalty of its grid (1) in every fold. Does a smaller one change anything? Own code for the solution.   python alonegrid.py nat|ucl"""
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from base import *
name = sys.argv[1]; s = setup(name); import numpy as np, cablea as c, heart as h
runs = c.runs_of(s["set"], ["cf2"]); HR = [h.rows(r)[:, :2] for r in runs]; VR = [c.vols(r) for r in runs]; Bl = c.lag_basis(); subs = [r["sub"] for r in runs]; Y7 = [r["Ynb"][c.FIRST:].astype(float) for r in runs]; Y = [c.zs(y) for y in Y7]; P = {}
for k, (tr, te) in c.splits_of(s["set"], runs, "tv").items():
    pop = np.mean([HR[i].var(0) for i in tr], 0); H = {i: c.lagged(h.causal(HR[i], pop), np.ones(2), VR[i][1], Bl) for i in tr + te}
    for lam in (.001, .01, .1, 1., 10., 100.):
        L, C = np.eye(H[tr[0]].shape[1]), 0.
        for q in sorted({subs[i] for i in tr}):
            ii = [i for i in tr if subs[i] == q]; X = np.concatenate([H[i] - H[i].mean(0) for i in ii]); S = X.T @ X; A = np.linalg.inv(lam * np.eye(len(S)) + .3 * S); L += A @ S; C = C + A @ (X.T @ np.concatenate([Y[i] for i in ii]))
        w = np.linalg.solve(L, C); P.update({(lam, i): H[i] @ w for i in te})
for lam in (.001, .01, .1, 1., 10., 100.):
    o = {}; [o.setdefault(subs[i], []).append(c.corr(p, Y7[i]).mean()) for (l, i), p in P.items() if l == lam]; print(name, "penalty", lam, show(np.array([np.mean(o[u]) for u in sorted(o)])))
