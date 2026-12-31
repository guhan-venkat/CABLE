"""How much does the answer of strict.py depend on the choice of courses, lags and runs? A grid of body controls; gain of the own other day on day 2, day 1 and both."""
import numpy as np, itertools
from engine import *
from strict import get, N, Z
def Q(r, src, S, lags, mot, deg):
    n = len(Y0[r]) + 12; C = [np.stack([np.r_[np.full(k, x[0]), x[:n - k]] for k in lags], 1) for c in S for x in [get(c, src, n)]] + [np.stack([np.linspace(-1, 1, n) ** k for k in range(deg + 1)], 1)]
    if mot: m = N[f"mot|{src}"]; C += [np.r_[m, np.repeat(m[-1:], max(0, n - len(m)), 0)][:n]]
    C = np.concatenate(C, 1)[12:]; C = np.c_[np.ones(len(C)), (C - C.mean(0)) / (C.std(0) + 1e-9)]; u, s, _ = np.linalg.svd(C, full_matrices=False); return u[:, s > s[0] * 1e-6]
R0 = [r for q in TESTED for d in (0, 1) for r in day_of(q, d) if f"day|{r}" in Z.files]; body = ["hr", "rv", "rr", "lvl"]; noise = ["hf", "mus", "eye"]
SETS = [("trend only", [], False), ("pulse, belt", body, False), ("pulse, belt, displacement", body + ["fd"], False), ("12 motion courses", [], True), ("pulse, belt, displacement, 12 motion", body + ["fd"], True), ("EEG noise", noise, False), ("pulse, belt, EEG noise", body + noise, False), ("pulse, belt, displacement, EEG noise", body + ["fd"] + noise, False), ("all", body + ["fd", "ramp"] + noise, True)]
for lt, lags in (("lags 0 2 4 6 8", (0, 2, 4, 6, 8)), ("lags 0 to 8", tuple(range(9)))):
    for chk in (False, True):
        R = [r for r in R0 if chk or task(r) != "checker"]; print(f"--- {lt}, checkerboard runs {'in' if chk else 'out'} ({len(R)} runs)")
        for name, S, mot in SETS:
            q_ = {r: Q(r, r, S, lags, mot, 3) for r in R}; c = lambda x, r: x - q_[r] @ (q_[r].T @ x); g, p0 = {}, {}
            for d in (0, 1):
                v = {a: np.array([np.mean([r7(c(Z[f"{a}|{r}"].astype(float), r), c(Z[f"target|{r}"].astype(float), r)) for r in day_of(q, d) if r in q_]) for q in TESTED]) for a in ("pop", "day", "sham")}; g[d] = v["day"] - v["pop"]; p0[d] = v["pop"].mean(); g["s", d] = v["day"] - v["sham"]
            print(f"  {name:40s} {np.mean([q_[r].shape[1] for r in R]):4.0f} regr.  population {p0[1]:.3f} {p0[0]:.3f} | day 2 {line(g[1])} | day 1 {line(g[0])} | both {line((g[0] + g[1]) / 2)} | own minus another person's, both {line((g['s', 0] + g['s', 1]) / 2)}", flush=True)
