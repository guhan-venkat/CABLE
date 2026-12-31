"""the closed form for left-out stretches against doing it: hide every stretch, predict it from the other known volumes with the locked krige"""
import sys, os; sys.path[:0] = [str(__import__("pathlib").Path(__file__).resolve().parents[1])]
import numpy as np, fill
r = np.random.default_rng(0); nf, d, h, rho = 2, 30, 4, .3
S = np.array([np.exp(-np.arange(200) / 6), .7 * np.exp(-np.arange(200) / 3)]); C = np.cov(r.normal(size=(200, d + h)).T) * .3; Lc = np.linalg.cholesky(C)
X = {i: r.normal(size=(120, d + h)) for i in (0, 1)}; w = r.normal(size=(d + h, nf)) * .1
vol = {0: np.r_[0:33, 50:97], 1: np.arange(100)}; new = np.r_[33:50, 97:120]; val = {i: r.normal(size=(len(vol[i]), nf)) for i in vol}; F = lambda i, v: (X[i][v] @ Lc, X[i][v][:, :d], X[i][v][:, d:])
V = [(0., 0.), (4e-4, 0.), (6.4e-3, 0.), (1e-3, 2e-4)]
giv = [(i, vol[i], X[i][vol[i]] @ w, F(i, vol[i]), val[i]) for i in (0, 1)]; P, Sd, LL = fill.krige_ev(giv, (0, new, X[0][new] @ w, F(0, new)), S, V, rho)
for k, (a, b) in enumerate(V):
    R = np.linalg.cholesky(a * C + rho * np.diag(np.r_[np.full(d, a), np.full(h, b)]) + 1e-12 * np.eye(d + h)); U = lambda i, v: X[i][v] @ R; g2 = [(i, vol[i], X[i][vol[i]] @ w, U(i, vol[i]), val[i]) for i in (0, 1)]; sd = np.zeros((len(new), nf)); p = fill.krige(g2, (0, new, X[0][new] @ w, U(0, new)), S, sd); sse = np.zeros(nf); o = [0, len(vol[0]), len(vol[0]) + len(vol[1])]
    for bl in fill.pieces(giv, 20):
        i = int(bl[0] >= o[1]); loc = bl - o[i]; keep = np.setdiff1d(np.arange(len(vol[i])), loc); g3 = [(i, vol[i][keep], X[i][vol[i][keep]] @ w, U(i, vol[i][keep]), val[i][keep]), g2[1 - i]]; q = fill.krige(g3, (i, vol[i][loc], X[i][vol[i][loc]] @ w, U(i, vol[i][loc])), S); sse += ((val[i][loc] - q) ** 2).sum(0)
    print((a, b), "prediction differs by", np.abs(p - P[k]).max(), "| its SD by", np.abs(sd - Sd[k]).max(), "| squared error of left-out stretches", LL[k, :, 1], "done by hand", sse, "stretch sizes", sorted({len(x) for x in fill.pieces(giv, 20)}))
