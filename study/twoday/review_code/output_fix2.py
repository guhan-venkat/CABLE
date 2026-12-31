"""output_fix.py made stricter: only the present and the past (shifts 0 to 4 volumes), start = the correction that fits the 15 other people best (so nothing general is counted as personal), and other people's days as control."""
import numpy as np, sys
from engine import *
Z = np.load("/data/rev/ens_and_targets.npz"); R = [r for q in TESTED for d in (0, 1) for r in day_of(q, d) if f"pop|{r}" in Z.files]; Y = {r: std(Y0[r]) for r in R}
P = {r: (lambda p: (p - p.mean(0)) / .29)(Z[f"pop|{r}"].astype(float)) for r in R}; dd = lambda i: U["days"][who(i)].index(ses(i)); runs = [i for i in R if f"day|{i}" in Z.files]
def feats(r, kind, j, S):
    p = P[r]; sh = lambda x, s: x if s == 0 else (np.r_[np.full(s, x[0]), x[:-s]] if s > 0 else np.r_[x[-s:], np.full(-s, x[-1])]); L = {"timing": [(j, s) for s in S], "mixing": [(k, 0) for k in range(7)], "both": [(k, s) for k in range(7) for s in S]}[kind]; X = np.stack([sh(p[:, k], s) for k, s in L], 1); return X - X.mean(0)
G = (100., 300., 1000., 3000., 10000., 30000.)
for name, S in (("past only, shifts 0 to 4", (0, 1, 2, 3, 4)), ("shifts -2 to 2", (-2, -1, 0, 1, 2))):
    for kind in ("timing", "mixing", "both"):
        if kind == "mixing" and S[0] < 0: continue
        F = {(r, j): feats(r, kind, j, S) for r in R for j in range(7)}; A = {k: x.T @ x for k, x in F.items()}; b = {(r, j): F[r, j].T @ Y[r][:, j] for r, j in F}; n = len(b[R[0], 0]); I = np.eye(n)
        TA = {(q, j): sum(A[r, j] for r in R if who(r) == q) for q in TESTED for j in range(7)}; Tb = {(q, j): sum(b[r, j] for r in R if who(r) == q) for q in TESTED for j in range(7)}
        gen = lambda out: [np.linalg.solve(sum(TA[x, j] for x in TESTED if x not in out) + 1000 * I, sum(Tb[x, j] for x in TESTED if x not in out)) for j in range(7)]
        def run(q, w0, donor, lam):
            o = {0: [], 1: []}; cache = {}
            for i in runs:
                if who(i) != q: continue
                K = tuple(k for k in day_of(donor, 1 - dd(i)) if ok_pair(i, k) and k in P)
                if not K: continue
                if K not in cache: cache[K] = [w0[j] + np.linalg.solve(sum(A[k, j] for k in K) + lam * I, sum(b[k, j] for k in K) - sum(A[k, j] for k in K) @ w0[j]) for j in range(7)]
                o[dd(i)].append(r7(np.stack([F[i, j] @ cache[K][j] for j in range(7)], 1), Y[i]))
            return np.array([np.mean(o[0]), np.mean(o[1])])
        base = lambda q, w0: np.array([np.mean([r7(np.stack([F[i, j] @ w0[j] for j in range(7)], 1), Y[i]) for i in runs if who(i) == q and dd(i) == d]) for d in (0, 1)])
        gp = {}                                                                     # penalty picked on pairs of other people
        W2 = {(q, x): gen({q, x}) for q in TESTED for x in TESTED if x < q}; w2 = lambda q, x: W2[max(q, x), min(q, x)]
        scr = {(q, x, l): run(x, w2(q, x), x, l).mean() for q in TESTED for x in TESTED if x != q for l in G}; pick = {q: max(G, key=lambda l: np.mean([scr[q, x, l] for x in TESTED if x != q])) for q in TESTED}
        raw = np.array([[np.mean([r7(P[i], Y[i]) for i in runs if who(i) == q and dd(i) == d]) for d in (0, 1)] for q in TESTED]); full = np.array([[np.mean([r7(Z[f"day|{i}"].astype(float), Y[i]) for i in runs if who(i) == q and dd(i) == d]) for d in (0, 1)] for q in TESTED])
        g0 = np.array([base(q, gen({q})) for q in TESTED]); own = np.array([run(q, gen({q}), q, pick[q]) for q in TESTED]); oth = np.array([np.mean([run(q, w2(q, x), x, pick[q]) - base(q, w2(q, x)) for x in TESTED if x != q], 0) for q in TESTED])
        print(f"== {kind}, {name}: {n} numbers a signal, penalties {sorted(set(pick.values()))}")
        for d in (1, 0): print(f"  day {d + 1}: population {raw[:, d].mean():.4f}, general correction {line(g0[:, d] - raw[:, d])} | own other day on top {line(own[:, d] - g0[:, d])} | another person's day {line(oth[:, d])}\n     all together against the population model {line(own[:, d] - raw[:, d])} | the full personal step {np.mean(full[:, d] - raw[:, d]):+.4f}, minus this {line(full[:, d] - own[:, d])}", flush=True)
