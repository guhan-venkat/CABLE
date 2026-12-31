"""Simplest form of a calibration: leave the population model as it is and only correct its seven output courses for the person, learnt on the other day.
 timing: each signal = own predicted course at 5 shifts (0 to 4 volumes, past only); mixing: each signal = the 7 predicted courses at shift 0; both: 7 x 5. Ridge towards the uncorrected prediction, penalty picked on the 15 other people.
If this gives the same gain, the personal weights hold nothing but a few numbers about the person's response."""
import numpy as np
from engine import *
Z = np.load("/data/rev/ens_and_targets.npz"); R = [r for q in TESTED for d in (0, 1) for r in day_of(q, d) if f"pop|{r}" in Z.files]; Y = {r: std(Y0[r]) for r in R}; S = (0, 1, 2, 3, 4)
P = {r: (lambda p: (p - p.mean(0)) / .29)(Z[f"pop|{r}"].astype(float)) for r in R}
def feats(r, kind, j):
    p = P[r]; sh = lambda x, s: np.roll(x, s) if s == 0 else (np.r_[np.full(s, x[0]), x[:-s]] if s > 0 else np.r_[x[-s:], np.full(-s, x[-1])]); L = {"timing": [(j, s) for s in S], "mixing": [(k, 0) for k in range(7)], "both": [(k, s) for k in range(7) for s in S]}[kind]; X = np.stack([sh(p[:, k], s) for k, s in L], 1); return X - X.mean(0), L.index((j, 0))
for kind in ("timing", "mixing", "both"):
    A, b, F, z = {}, {}, {}, {}
    for r in R:
        for j in range(7): X, z[j] = feats(r, kind, j); F[r, j] = X; A[r, j] = X.T @ X; b[r, j] = X.T @ Y[r][:, j]
    def pred(i, K, lam, donor_scale):
        o = []
        for j in range(7): w0 = np.zeros(len(b[i, j])); w0[z[j]] = donor_scale[j]; M = sum(A[k, j] for k in K); v = sum(b[k, j] for k in K); o.append(F[i, j] @ (w0 + np.linalg.solve(M + lam * np.eye(len(w0)), v - M @ w0)))
        return np.stack(o, 1)
    G = (30., 100., 300., 1000., 3000., 10000., 30000.); runs = [i for i in R if f"day|{i}" in Z.files]; K_ = {i: [k for k in day_of(who(i), 1 - U["days"][who(i)].index(ses(i))) if ok_pair(i, k) and k in P] for i in runs}
    gain = {}
    for q in TESTED:
        sc = [np.mean([sum(b[r, j][z[j]] for r in R if who(r) == x) / sum(A[r, j][z[j], z[j]] for r in R if who(r) == x) for x in TESTED if x != q]) for j in range(7)]
        for i in runs:
            for lam in G:
                if who(i) == q: gain[i, lam] = r7(pred(i, K_[i], lam, sc), Y[i]) - r7(P[i], Y[i])
    per = {(q, d, lam): np.mean([gain[i, lam] for i in runs if who(i) == q and U["days"][q].index(ses(i)) == d]) for q in TESTED for d in (0, 1) for lam in G}
    pick = {q: max(G, key=lambda l: np.mean([per[x, d, l] for x in TESTED if x != q for d in (0, 1)])) for q in TESTED}
    for d in (1, 0): full = np.array([np.mean([r7(Z[f"day|{i}"].astype(float), Y[i]) - r7(P[i], Y[i]) for i in runs if who(i) == q and U["days"][q].index(ses(i)) == d]) for q in TESTED]); x = np.array([per[q, d, pick[q]] for q in TESTED]); print(f"{kind}: day {d + 1} {line(x)} | the full personal step {full.mean():+.4f}, full minus this {line(full - x)} | correlation of the two over people {np.corrcoef(full, x)[0, 1]:+.2f}  penalties {sorted(set(pick.values()))}", flush=True)
