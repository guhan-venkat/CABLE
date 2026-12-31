"""Exploration: does the time since the start of the scan predict fMRI in new people, alone and beyond CABLE?
Time alone: the average course of a signal over the scans of the other people (smoothed by a Gaussian of WIDTH volumes, own person left out). Joined: two weights per signal, fitted on the other people.
python side/elapsed.py SET [all|dev] CABLE_KIND:PATH"""
import sys, os; sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from versus import *
from scipy.ndimage import gaussian_filter1d
set_, who, path = sys.argv[1:4]; Y = {r["run"]: zs(r["Ynb"][FIRST:].astype(float)) for r in runs_of(set_, ["cf2"])}
if who == "dev": Y = {n: y for n, y in Y.items() if person(n) not in HELD}
P = {}
for (s, n), p in read(path, Y).items(): P.setdefault(n, []).append(zs(p))
P = {n: zs(np.mean(v, 0)) for n, v in P.items()}; names = [n for n in Y if n in P]; U = sorted({person(n) for n in names}); L = max(len(Y[n]) for n in names)
ci = lambda d: tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); by = lambda R: np.array([np.mean([R[n] for n in names if person(n) == u], 0) for u in U])
def course(u, w):
    A = np.full((sum(person(n) != u for n in names), L, 7), np.nan)
    for i, n in enumerate([n for n in names if person(n) != u]): A[i, :len(Y[n])] = Y[n]
    return gaussian_filter1d(np.nanmean(A, 0), w, axis=0) if w else np.nanmean(A, 0)
base = by({n: corr(P[n], Y[n]) for n in names}); print(set_, who, len(U), "people; CABLE", round(base.mean(), 4))
for w in (0, 2, 5, 10, 20, 40):
    T = {u: course(u, w) for u in U}; X = {n: zs(T[person(n)][:len(Y[n])]) for n in names}; a = by({n: corr(X[n], Y[n]) for n in names}); J = {}
    for u in U:
        tr = [n for n in names if person(n) != u]; W = []
        for s in range(7):
            A = np.zeros((2, 2)); b = np.zeros(2)
            for n in tr: Z = np.c_[P[n][:, s], X[n][:, s]] / np.sqrt(len(Y[n])); A += Z.T @ Z; b += Z.T @ Y[n][:, s] / np.sqrt(len(Y[n]))
            W.append(np.linalg.solve(A + 1e-6 * np.eye(2), b))
        for n in names:
            if person(n) == u: J[n] = corr(np.stack([P[n][:, s] * W[s][0] + X[n][:, s] * W[s][1] for s in range(7)], 1), Y[n])
    d = by(J).mean(1) - base.mean(1); print(f"  smoothing {w:2d} volumes: time alone {a.mean():+.4f} ({(a.mean(1) > 0).sum()}/{len(U)}), CABLE and time {by(J).mean():.4f}, gain {d.mean():+.4f} [{d.mean() - ci(d):+.4f}, {d.mean() + ci(d):+.4f}] {(d > 0).sum()}/{len(U)}")
