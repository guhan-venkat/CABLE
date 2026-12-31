"""Is the strength of the body model real?  1 courses of another person's run (belt and pulse)  2 strictly the past: belt windows and pulse from at least 1 s before the volume  3 by signal and by task
4 the saved CABLE predictions after breathing, pulse and displacement are regressed out of target and prediction, run by run (as in nuis_test.py)"""
import sys, numpy as np
from engine import *
import body_only as BO
b = np.load("/data/rev/breath.npz"); N0 = {k: BO.N[k] for k in BO.N.files}
for r in RUNS:
    for c in ("rv", "rr", "lvl"): N0[f"{c}|{r}"] = b[f"{c}|{r}"] if f"{c}|{r}" in b.files else np.zeros(len(N0[f"hr|{r}"]))
BO.N = N0; Y = {r: std(Y0[r]) for r in RUNS}; people = sorted({who(r) for r in RUNS}); Z = np.load("/data/rev/ens_and_targets.npz"); SIG = ["cuneus", "Heschl", "middle frontal", "precuneus", "putamen", "thalamus", "global"]
def fit(X):
    p = X[RUNS[0]].shape[1]; I = np.eye(p); T = {r: (X[r].T @ X[r], X[r].T @ Y[r]) for r in RUNS}; tot = {q: [sum(T[r][k] for r in RUNS if who(r) == q) for k in (0, 1)] for q in people}; o = {"pop": {}, "day": {}}
    w_ = lambda out, lam: np.linalg.solve(sum(tot[q][0] for q in people if q not in out) + lam * I, sum(tot[q][1] for q in people if q not in out))
    def pers(w, K, l2): A = sum(T[j][0] for j in K); c = sum(T[j][1] for j in K); return w + np.linalg.solve(A + l2 * I, c - A @ w)
    for q in TESTED:                                                               # penalties fixed at the values picked most often, no search here
        w = w_({q}, 300.)
        for d in (0, 1):
            for i in day_of(q, d):
                K = [j for j in day_of(q, 1 - d) if ok_pair(i, j)]
                if K: o["pop"][i], o["day"][i] = X[i] @ w, X[i] @ pers(w, K, 1000.)
    return o
def tell(name, o):
    for d in (1, 0): f = lambda a: np.array([np.mean([r7(o[a][i], Y[i]) for i in day_of(q, d) if i in o[a]]) for q in TESTED]); print(f"{name}: day {d + 1} population {f('pop').mean():+.4f}, own other day {line(f('day') - f('pop'))}", flush=True)
S = ["hr", "rv", "rr", "lvl"]; X = {r: BO.X_(r, S) for r in RUNS}; o = fit(X); tell("pulse + breathing", o)
rng = np.random.default_rng(5); src = {r: rng.choice([q for q in RUNS if who(q) != who(r) and len(Y0[q]) >= len(Y0[r])]) if any(who(q) != who(r) and len(Y0[q]) >= len(Y0[r]) for q in RUNS) else r for r in RUNS}; tell("the same courses of another person's run", fit({r: X[src[r]][:len(Y0[r])] - X[src[r]][:len(Y0[r])].mean(0) for r in RUNS}))
same = {}
for r in RUNS: L = [q for q in RUNS if who(q) != who(r) and task(q) == task(r) and len(Y0[q]) >= len(Y0[r])]; same[r] = rng.choice(L) if L else src[r]
tell("the same courses of another person in the same film", fit({r: X[same[r]][:len(Y0[r])] - X[same[r]][:len(Y0[r])].mean(0) for r in RUNS}))
BO.L = range(2, 12); tell("pulse + breathing, 4 to 23 s before the volume (belt window ends 1 s before the middle of the volume)", fit({r: BO.X_(r, S) for r in RUNS})); BO.L = range(0, 9)
for d in (1, 0): print(f"day {d + 1} by signal, pulse + breathing against CABLE, population:", {s: (round(float(np.mean([np.mean([np.corrcoef(o['pop'][i][:, j], Y[i][:, j])[0, 1] for i in day_of(q, d) if i in o['pop']]) for q in TESTED])), 3), round(float(np.mean([np.mean([np.corrcoef(Z[f'pop|{i}'][:, j], Y[i][:, j])[0, 1] for i in day_of(q, d) if f'day|{i}' in Z.files]) for q in TESTED])), 3)) for j, s in enumerate(SIG)})
for t, sel in (("rest", lambda r: task(r) == "rest"), ("films", lambda r: task(r) not in ("rest", "checker", "inscapes")), ("checkerboard", lambda r: task(r) == "checker"), ("Inscapes", lambda r: task(r) == "inscapes")):
    v = [(np.mean([r7(o["pop"][i], Y[i]) for i in L]), np.mean([r7(Z[f"pop|{i}"].astype(float), Y[i]) for i in L])) for q in TESTED for L in [[i for d in (0, 1) for i in day_of(q, d) if i in o["pop"] and f"day|{i}" in Z.files and sel(i)]] if L]; print(f"{t}: {len(v)} people, pulse + breathing {np.mean([a for a, _ in v]):.3f}, CABLE {np.mean([c for _, c in v]):.3f}")
def lagm(x, n): x = np.r_[x, np.full(max(0, n - len(x)), x[-1])][:n]; return np.stack([np.r_[np.full(k, x[0]), x[:n - k]] for k in range(0, 9)], 1)
for name, S in (("breathing", ["rv", "rr", "lvl"]), ("pulse + breathing", ["hr", "rv", "rr", "lvl"]), ("pulse + breathing + displacement", ["hr", "rv", "rr", "lvl", "fd"])):
    Q = {}
    for r in RUNS:
        n = len(Y0[r]) + 12; C = np.concatenate([np.ones((n, 1))] + [lagm(N0[f"{s}|{r}"].astype(float), n) for s in S], 1)[12:]; C = np.c_[C[:, :1], (C[:, 1:] - C[:, 1:].mean(0)) / (C[:, 1:].std(0) + 1e-9)]; u, s, _ = np.linalg.svd(C, full_matrices=False); Q[r] = u[:, s > s[0] * 1e-6]
    c = lambda x, r: x - Q[r] @ (Q[r].T @ x)
    for d in (1, 0): v = {a: np.array([np.mean([r7(c(Z[f"{a}|{r}"].astype(float), r), c(Z[f"target|{r}"].astype(float), r)) for r in day_of(q, d) if f"day|{r}" in Z.files]) for q in TESTED]) for a in ("pop", "day", "sham")}; print(f"regressed out run by run: {name}, day {d + 1}: population {v['pop'].mean():.4f}, gain {line(v['day'] - v['pop'])}, another person's day {np.mean(v['sham'] - v['pop']):+.4f}, regressors {np.mean([Q[r].shape[1] for r in RUNS]):.0f}", flush=True)
