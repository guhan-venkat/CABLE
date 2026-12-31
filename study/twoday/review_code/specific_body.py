"""The regional part (global signal out, as in specific.py) for the body model, and what the EEG and its calibration add there."""
import numpy as np
from engine import *
import body_only as BO
from specific import sp, r6, Z
b = np.load("/data/rev/breath.npz"); N0 = {k: BO.N[k] for k in BO.N.files}
for r in RUNS:
    for c in ("rv", "rr", "lvl"): N0[f"{c}|{r}"] = b[f"{c}|{r}"] if f"{c}|{r}" in b.files else np.zeros(len(N0[f"hr|{r}"]))
BO.N = N0; Y = {r: std(Y0[r]) for r in RUNS}; X = {r: BO.X_(r, ["hr", "rv", "rr", "lvl", "fd"]) for r in RUNS}; people = sorted({who(r) for r in RUNS}); I = np.eye(X[RUNS[0]].shape[1]); T = {r: (X[r].T @ X[r], X[r].T @ Y[r]) for r in RUNS}; tot = {q: [sum(T[r][k] for r in RUNS if who(r) == q) for k in (0, 1)] for q in people}; B = {"pop": {}, "day": {}}
for q in TESTED:
    w = np.linalg.solve(sum(tot[x][0] for x in people if x != q) + 300 * I, sum(tot[x][1] for x in people if x != q))
    for d in (0, 1):
        for i in day_of(q, d):
            K = [j for j in day_of(q, 1 - d) if ok_pair(i, j)]
            if K and f"day|{i}" in Z.files: A = sum(T[j][0] for j in K); c = sum(T[j][1] for j in K); B["pop"][i], B["day"][i] = X[i] @ w, X[i] @ (w + np.linalg.solve(A + 1000 * I, c - A @ w))
c_ = lambda a, i: sp(Z[f"{a}|{i}"].astype(float)); y_ = {i: sp(Y[i]) for i in B["pop"]}; s_ = lambda x: x / (x.std(0) + 1e-9)
def part(p, y, c): k = lambda x: x - c * ((x * c).sum(0) / ((c * c).sum(0) + 1e-12)); return r6(k(p), k(y))
for d in (1, 0):
    m = lambda f: np.array([np.mean([f(i) for i in day_of(q, d) if i in B["pop"]]) for q in TESTED]); L = {q: [i for i in day_of(q, d) if i in B["pop"]] for q in TESTED}
    a, c = m(lambda i: r6(sp(B["pop"][i]), y_[i]).mean()), m(lambda i: r6(sp(B["day"][i]), y_[i]).mean()); e, f = m(lambda i: r6(c_("pop", i), y_[i]).mean()), m(lambda i: r6(c_("day", i), y_[i]).mean())
    print(f"day {d + 1}, global signal out: pulse + belt + displacement population {a.mean():.4f}, own other day {line(c - a)} | CABLE population {e.mean():.4f}, own other day {line(f - e)} | CABLE minus body: population {line(e - a)}, both with own day {line(f - c)}")
    g = [m(lambda i: part(c_(x, i), y_[i], sp(B["day"][i])).mean()) for x in ("pop", "day", "sham")]; print(f"    partial r of CABLE given the calibrated body: {g[0].mean():.4f}, own other day {line(g[1] - g[0])}, another person's day {line(g[2] - g[0])}")
    def stack(u, v):
        o = []
        for q in TESTED: tr = [i for x in TESTED if x != q for i in L[x]]; W = np.stack([np.linalg.lstsq(np.stack([np.concatenate([M(i)[:, s] for i in tr]) for M in (u, v)], 1), np.concatenate([y_[i][:, s] for i in tr]), rcond=None)[0] for s in range(6)], 1); o.append(np.mean([r6(u(i) * W[0] + v(i) * W[1], y_[i]).mean() for i in L[q]]))
        return np.array(o)
    cp, cd, bd = (lambda i: c_("pop", i)), (lambda i: c_("day", i)), (lambda i: sp(B["day"][i])); x, y = stack(cp, bd), stack(cd, bd); print(f"    stacked on the calibrated body: population CABLE {x.mean():.4f}, own other day in CABLE {line(y - x)}, CABLE added to the body {line(y - c)}", flush=True)
