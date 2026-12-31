"""Does the gain live in the body? Body courses are regressed out of prediction and target, run by run, in growing sets. Beside each set the same number of courses from another person's run (lost degrees of freedom)."""
import json, numpy as np, sys
from engine import U, TESTED, day_of, r7, line, who, RUNS, ci
Z = np.load("/data/rev/ens_and_targets.npz"); N = np.load("/data/rev/nuis.npz"); L = (0, 1, 2, 3, 4, 6, 8)
def lagm(x, n): x = np.r_[x, np.full(max(0, n - len(x)), x[-1])][:n]; return np.stack([np.r_[np.full(k, x[0]), x[:n - k]] for k in L], 1)
SETS = {"nothing": [], "displacement, pulse": ["fd", "hr"], "+ R wave height (breathing)": ["fd", "hr", "ramp"], "+ EEG noise: movement, muscle, eyes": ["fd", "hr", "ramp", "hf", "mus", "eye"], "EEG loudness alone (1-45 Hz, and fast noise)": ["loud", "hf"], "slow waves 1-4 Hz": ["dl"]}
rng = np.random.default_rng(1); long = {r: len(N[f"fd|{r}"]) for r in RUNS}; mate = {r: rng.choice([q for q in RUNS if who(q) != who(r) and long[q] >= long[r]]) for r in RUNS}
def proj(r, S, extra, src):
    n = len(Z[f"target|{r}"]) + 12; C = [np.ones((n, 1))] + [lagm(np.log(N[f"{s}|{src}"] + .02) if s == "fd" else N[f"{s}|{src}"], n) for s in S] + ([lagm(N[f"fd|{src}"], n)] if "fd" in S else [])
    if extra: m = N[f"mot|{src}"]; m = np.r_[m, np.repeat(m[-1:], max(0, n - len(m)), 0)][:n]; C += [m]; C += [np.stack([np.linspace(-1, 1, n) ** k for k in (1, 2, 3)], 1)]
    C = np.concatenate(C, 1)[12:]; C = np.c_[C[:, :1], (C[:, 1:] - C[:, 1:].mean(0)) / (C[:, 1:].std(0) + 1e-9)]; u, s, _ = np.linalg.svd(C, full_matrices=False); u = u[:, s > s[0] * 1e-6]; return u
for own in (True, False):
    print("body courses of the same run" if own else "body courses of another person's run (control)")
    for name, S in list(SETS.items()) + [("all of the above + 12 motion courses + cubic", ["fd", "hr", "ramp", "hf", "mus", "eye", "loud", "dl"])]:
        if not S and not own: continue
        Q = {r: proj(r, S, name.startswith("all"), r if own else mate[r]) for q in TESTED for d in (0, 1) for r in day_of(q, d) if f"day|{r}" in Z.files}; c = lambda x, r: x - Q[r] @ (Q[r].T @ x)
        for d in (1, 0):
            v = {a: [np.mean([r7(c(Z[f"{a}|{r}"], r), c(Z[f"target|{r}"], r)) for r in day_of(q, d) if r in Q]) for q in TESTED] for a in ("pop", "day", "sham", "same")}
            print(f"  {name:48s} day {d + 1}  regressors {np.mean([Q[r].shape[1] for r in Q]):.0f}  pop {np.mean(v['pop']):.3f}  day-pop {line(np.subtract(v['day'], v['pop']))} | day-sham {np.mean(np.subtract(v['day'], v['sham'])):+.4f} | same-pop {np.mean(np.subtract(v['same'], v['pop'])):+.4f}", flush=True)
