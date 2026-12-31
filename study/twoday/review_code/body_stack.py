"""Is the gain of the saved CABLE predictions the body's gain? Body-only model (past only, 0 to 8 volumes before), population and personal, for every test run; saved. Then
 a  stacking: target ~ a CABLE + b body, a and b per signal from the other people (same arms, same day). Four cells: each part with or without the own other day.
 b  partial r per run: CABLE given the body prediction, and the body given CABLE
 c  check of the body model: courses of another person's run of the same length or longer in place of the own ones"""
import sys, numpy as np
from engine import *
import body_only as BO
from body_only import X_
if len(sys.argv) > 1 and sys.argv[1] == "breath":
    b = np.load("/data/rev/breath.npz"); BO.N = {**{k: BO.N[k] for k in BO.N.files}, **{f"{c}|{r}": (b[f"{c}|{r}"] if f"{c}|{r}" in b.files else np.zeros(len(BO.N[f"hr|{r}"]))) for r in RUNS for c in ("rv", "rr", "lvl")}}
Z = np.load("/data/rev/ens_and_targets.npz"); Y = {r: std(Y0[r]) for r in RUNS}; people = sorted({who(r) for r in RUNS}); cab = {a: {r: Z[f"{a}|{r}"].astype(float) for d in (0, 1) for q in TESTED for r in day_of(q, d) if f"{a}|{r}" in Z.files} for a in ("pop", "day", "sham")}
def body(S, wrong=False):
    rng = np.random.default_rng(3); X = {r: X_(r, S) for r in RUNS}
    if wrong: src = {r: rng.choice([q for q in RUNS if who(q) != who(r) and len(Y0[q]) >= len(Y0[r])]) if any(who(q) != who(r) and len(Y0[q]) >= len(Y0[r]) for q in RUNS) else None for r in RUNS}; X = {r: (X[src[r]][:len(Y0[r])] - X[src[r]][:len(Y0[r])].mean(0)) for r in RUNS}
    p = X[RUNS[0]].shape[1]; I = np.eye(p); T = {r: (X[r].T @ X[r], X[r].T @ Y[r]) for r in RUNS}; tot = {q: [sum(T[r][k] for r in RUNS if who(r) == q) for k in (0, 1)] for q in people}
    w_ = lambda out, lam: np.linalg.solve(sum(tot[q][0] for q in people if q not in out) + lam * I, sum(tot[q][1] for q in people if q not in out))
    def pers(w, K, l2): A = sum(T[j][0] for j in K); b = sum(T[j][1] for j in K); return w + np.linalg.solve(A + l2 * I, b - A @ w)
    def pred(q, d, w, l2): return {i: (X[i] @ w, X[i] @ pers(w, K, l2)) for i in day_of(q, d) for K in [[j for j in day_of(q, 1 - d) if ok_pair(i, j)]] if K}
    sc = lambda P: np.mean([r7(p[1], Y[i]) for i, p in P.items()]); o = {"pop": {}, "day": {}}
    for q in TESTED:
        rest = [x for x in TESTED if x != q]; g = max(((lam, l2) for lam in (300., 3000.) for l2 in (300., 1000., 3000., 1e4)), key=lambda g: np.mean([sc(pred(x, d, w_({q, x}, g[0]), g[1])) for x in rest for d in (0, 1)])); w = w_({q}, g[0])
        for d in (0, 1):
            for i, (a, b) in pred(q, d, w, g[1]).items(): o["pop"][i], o["day"][i] = a, b
    return o
def per(f, d): return np.array([np.mean([f(i) for i in day_of(q, d) if i in cab["day"]]) for q in TESTED])
def partial(p, y, c):
    p, y, c = (x - x.mean(0) for x in (p, y, c)); k = lambda x: x - c * ((x * c).sum(0) / ((c * c).sum(0) + 1e-12)); return r7(k(p), k(y))
SETS = {"breathing belt (depth, rate, level)": ["rv", "rr", "lvl"], "heart rate + breathing": ["hr", "rv", "rr", "lvl"], "heart rate + breathing + displacement (nothing from the EEG electrodes)": ["hr", "rv", "rr", "lvl", "fd"]} if sys.argv[1:] == ["breath"] else {"heart rate + displacement (nothing from the EEG electrodes)": ["hr", "fd"]} if len(sys.argv) > 1 else {"heart rate": ["hr"], "R wave height": ["ramp"], "heart rate + R wave height": ["hr", "ramp"], "ECG + EEG noise + displacement": ["hr", "ramp", "hf", "mus", "eye", "fd"]}
for name, S in SETS.items():
    B = body(S); print(f"== {name}")
    for d in (1, 0):
        L = {q: [i for i in day_of(q, d) if i in cab["day"]] for q in TESTED}; pb, db, pc, dc = (per(lambda i: r7(P[i], Y[i]), d) for P in (B["pop"], B["day"], cab["pop"], cab["day"]))
        print(f"  day {d + 1}: body alone population {pb.mean():.4f}, gain {line(db - pb)} | CABLE {pc.mean():.4f}, gain {line(dc - pc)} | body minus CABLE, both with the own day {line(db - dc)}")
        def stack(c, b):
            o = []
            for q in TESTED:
                tr = [i for x in TESTED if x != q for i in L[x]]; W = np.stack([np.linalg.lstsq(np.stack([np.concatenate([M[i][:, s] - M[i][:, s].mean() for i in tr]) for M in (c, b)], 1), np.concatenate([Y[i][:, s] for i in tr]), rcond=None)[0] for s in range(7)], 1); o.append(np.mean([r7(c[i] * W[0] + b[i] * W[1], Y[i]) for i in L[q]]))
            return np.array(o)
        s = {(x, y): stack(cab[x], B[y]) for x in ("pop", "day") for y in ("pop", "day")}
        print(f"     stacked: both population {s['pop', 'pop'].mean():.4f} | own day in CABLE only {line(s['day', 'pop'] - s['pop', 'pop'])} | own day in the body part only {line(s['pop', 'day'] - s['pop', 'pop'])} | own day in both {s['day', 'day'].mean():.4f}")
        print(f"     own day in CABLE on top of a body part that has it {line(s['day', 'day'] - s['pop', 'day'])}   | own day in the body part on top of CABLE that has it {line(s['day', 'day'] - s['day', 'pop'])}")
        print(f"     another person's day in CABLE on top of the calibrated body {line(stack(cab['sham'], B['day']) - s['pop', 'day'])}")
        print(f"     CABLE added to the body, both with own day: {line(s['day', 'day'] - db)}   | body added to CABLE {line(s['day', 'day'] - dc)}")
        g = [per(lambda i: partial(cab[a][i], Y[i], B[b][i]), d) for a, b in (("pop", "pop"), ("day", "pop"), ("pop", "day"), ("day", "day"))]; h = [per(lambda i: partial(B[a][i], Y[i], cab[b][i]), d) for a, b in (("pop", "pop"), ("day", "pop"), ("day", "day"))]
        print(f"     partial r of CABLE given the body: {g[0].mean():.4f}, with own day {g[1].mean():.4f}, gain {line(g[1] - g[0])}; given the calibrated body {g[2].mean():.4f} -> {g[3].mean():.4f}, gain {line(g[3] - g[2])}")
        print(f"     same, another person's day in CABLE given the calibrated body {line(per(lambda i: partial(cab['sham'][i], Y[i], B['day'][i]), d) - g[2])}")
        print(f"     partial r of the body given CABLE: {h[0].mean():.4f}, with own day {h[1].mean():.4f}, gain {line(h[1] - h[0])}; given the calibrated CABLE {h[2].mean():.4f}", flush=True)
W = body(["hr", "ramp"], wrong=True); print("== check: courses of another person's run:", [f"day {d + 1} population {per(lambda i: r7(W['pop'][i], Y[i]), d).mean():+.4f}, own other day {per(lambda i: r7(W['day'][i], Y[i]) - r7(W['pop'][i], Y[i]), d).mean():+.4f}" for d in (1, 0)])
