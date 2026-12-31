"""The strictest body control: pulse, belt (depth, rate, level), displacement, R wave height, EEG noise (movement, muscle, eyes) at 0, 2, 4, 6, 8 volumes before, 12 motion courses, cubic trend; out of target and prediction, run by run.
Control: the same courses of another person's run. Checkerboard runs (86 volumes) left out here, they are too short for so many courses."""
import numpy as np
from engine import *
N = np.load("/data/rev/nuis.npz"); b = np.load("/data/rev/breath.npz"); Z = np.load("/data/rev/ens_and_targets.npz"); rng = np.random.default_rng(8)
def get(c, r, n): x = b[f"{c}|{r}"] if f"{c}|{r}" in b.files else (N[f"{c}|{r}"] if f"{c}|{r}" in N.files else np.zeros(n)); x = np.log(x + .02) if c == "fd" else x; return np.r_[x, np.full(max(0, n - len(x)), x[-1])][:n].astype(float)
def Q(r, src, S, mot=True):
    n = len(Y0[r]) + 12; C = [np.stack([np.r_[np.full(k, x[0]), x[:n - k]] for k in (0, 2, 4, 6, 8)], 1) for c in S for x in [get(c, src, n)]] + [np.stack([np.linspace(-1, 1, n) ** k for k in (0, 1, 2, 3)], 1)]
    if mot: m = N[f"mot|{src}"]; C += [np.r_[m, np.repeat(m[-1:], max(0, n - len(m)), 0)][:n]]
    C = np.concatenate(C, 1)[12:]; C = np.c_[np.ones(len(C)), (C - C.mean(0)) / (C.std(0) + 1e-9)]; u, s, _ = np.linalg.svd(C, full_matrices=False); return u[:, s > s[0] * 1e-6]
if __name__ == "__main__":
  R = [r for q in TESTED for d in (0, 1) for r in day_of(q, d) if f"day|{r}" in Z.files and task(r) != "checker"]; mate = {r: rng.choice([x for x in RUNS if who(x) != who(r) and len(Y0[x]) >= len(Y0[r])] or [x for x in RUNS if who(x) != who(r)]) for r in R}; allS = ["hr", "rv", "rr", "lvl", "fd", "ramp", "hf", "mus", "eye"]
  for name, S, m, other in (("nothing but the cubic trend", [], False, False), ("all body and noise courses", allS, True, False), ("the same courses of another person's run", allS, True, True)):
      q_ = {r: Q(r, mate[r] if other else r, S, m) for r in R}; c = lambda x, r: x - q_[r] @ (q_[r].T @ x)
      for d in (1, 0):
          P = [q for q in TESTED if any(r in q_ for r in day_of(q, d))]; v = {a: np.array([np.mean([r7(c(Z[f"{a}|{r}"].astype(float), r), c(Z[f"target|{r}"].astype(float), r)) for r in day_of(q, d) if r in q_]) for q in P]) for a in ("pop", "day", "sham", "same")}
          print(f"{name} ({np.mean([q_[r].shape[1] for r in R]):.0f} regressors), day {d + 1}: population {v['pop'].mean():.4f} | own other day {line(v['day'] - v['pop'])} | another person's day {line(v['sham'] - v['pop'])} | same day {np.mean(v['same'] - v['pop']):+.4f}", flush=True)
