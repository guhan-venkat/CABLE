"""The body model without the breathing belt: pulse rate and head displacement only.  1 strength, another person's courses, past only  2 people who gain  3 global signal out, what the EEG adds  4 regressed out run by run"""
import numpy as np
from scipy.stats import spearmanr
from engine import *
import body_only as BO
from specific import sp, r6, Z
Y = {r: std(Y0[r]) for r in RUNS}; people = sorted({who(r) for r in RUNS})
def fit(X):
    I = np.eye(X[RUNS[0]].shape[1]); T = {r: (X[r].T @ X[r], X[r].T @ Y[r]) for r in RUNS}; tot = {q: [sum(T[r][k] for r in RUNS if who(r) == q) for k in (0, 1)] for q in people}; o = {"pop": {}, "day": {}}
    for q in TESTED:
        w = np.linalg.solve(sum(tot[x][0] for x in people if x != q) + 300 * I, sum(tot[x][1] for x in people if x != q))
        for d in (0, 1):
            for i in day_of(q, d):
                K = [j for j in day_of(q, 1 - d) if ok_pair(i, j)]
                if K and f"day|{i}" in Z.files: A = sum(T[j][0] for j in K); c = sum(T[j][1] for j in K); o["pop"][i], o["day"][i] = X[i] @ w, X[i] @ (w + np.linalg.solve(A + 1000 * I, c - A @ w))
    return o
def tell(name, o):
    for d in (1, 0): f = lambda a: np.array([np.mean([r7(o[a][i], Y[i]) for i in day_of(q, d) if i in o[a]]) for q in TESTED]); print(f"{name}: day {d + 1} population {f('pop').mean():+.4f}, own other day {line(f('day') - f('pop'))}", flush=True)
rng = np.random.default_rng(5); src = {r: (lambda L: rng.choice(L) if L else r)([q for q in RUNS if who(q) != who(r) and len(Y0[q]) >= len(Y0[r])]) for r in RUNS}
for name, S in (("pulse", ["hr"]), ("displacement", ["fd"]), ("pulse + displacement", ["hr", "fd"])):
    X = {r: BO.X_(r, S) for r in RUNS}; B = fit(X); tell(name, B); tell(f"  {name}, courses of another person's run", fit({r: X[src[r]][:len(Y0[r])] - X[src[r]][:len(Y0[r])].mean(0) for r in RUNS})); BO.L = range(2, 12); tell(f"  {name}, only 4 to 23 s before the volume", fit({r: BO.X_(r, S) for r in RUNS})); BO.L = range(0, 9)
e = {d: np.array([np.mean([r7(Z[f"day|{i}"].astype(float), Y[i]) - r7(Z[f"pop|{i}"].astype(float), Y[i]) for i in day_of(q, d) if i in B["pop"]]) for q in TESTED]) for d in (0, 1)}; b = {d: np.array([np.mean([r7(B["day"][i], Y[i]) - r7(B["pop"][i], Y[i]) for i in day_of(q, d) if i in B["pop"]]) for q in TESTED]) for d in (0, 1)}
print("people: EEG gain against body gain (pulse + displacement), Spearman day 2", round(float(spearmanr(e[1], b[1])[0]), 2), "day 1", round(float(spearmanr(e[0], b[0])[0]), 2), "both", round(float(spearmanr(e[0] + e[1], b[0] + b[1])[0]), 2))
c_ = lambda a, i: sp(Z[f"{a}|{i}"].astype(float)); y_ = {i: sp(Y[i]) for i in B["pop"]}
for d in (1, 0):
    L = {q: [i for i in day_of(q, d) if i in B["pop"]] for q in TESTED}; m = lambda f: np.array([np.mean([f(i) for i in L[q]]) for q in TESTED]); a, c = m(lambda i: r6(sp(B["pop"][i]), y_[i]).mean()), m(lambda i: r6(sp(B["day"][i]), y_[i]).mean()); print(f"day {d + 1}, global signal out: pulse + displacement population {a.mean():.4f}, own other day {line(c - a)}")
    def stack(u, v):
        o = []
        for q in TESTED: tr = [i for x in TESTED if x != q for i in L[x]]; W = np.stack([np.linalg.lstsq(np.stack([np.concatenate([M(i)[:, s] for i in tr]) for M in (u, v)], 1), np.concatenate([y_[i][:, s] for i in tr]), rcond=None)[0] for s in range(6)], 1); o.append(np.mean([r6(u(i) * W[0] + v(i) * W[1], y_[i]).mean() for i in L[q]]))
        return np.array(o)
    bd = lambda i: sp(B["day"][i]); x, y, z = (stack(lambda i, k=k: c_(k, i), bd) for k in ("pop", "day", "sham")); print(f"    on top of the calibrated body: own other day in CABLE {line(y - x)}, another person's day {line(z - x)}, CABLE added to the body {line(y - c)}", flush=True)
for name, S in (("pulse", ["hr"]), ("pulse + displacement", ["hr", "fd"])):
    Q = {}
    for i in B["pop"]: x = BO.X_(i, S); x = np.c_[np.ones(len(x)), x]; u, s, _ = np.linalg.svd(x, full_matrices=False); Q[i] = u[:, s > s[0] * 1e-6]
    k = lambda x, i: x - Q[i] @ (Q[i].T @ x)
    for d in (1, 0): v = {a: np.array([np.mean([r7(k(Z[f"{a}|{i}"].astype(float), i), k(Y[i], i)) for i in day_of(q, d) if i in Q]) for q in TESTED]) for a in ("pop", "day", "sham")}; print(f"regressed out run by run: {name}, day {d + 1}: population {v['pop'].mean():.4f}, gain {line(v['day'] - v['pop'])}, another person's day {np.mean(v['sham'] - v['pop']):+.4f}, regressors {np.mean([q.shape[1] for q in Q.values()]):.0f}", flush=True)
