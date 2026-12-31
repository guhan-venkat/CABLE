"""The same simple model fed with body and noise courses in place of the EEG bands: how well do they alone predict the fMRI, and does the other day help them too?
Courses per volume (nuis.npz), each run detrended and scaled, read at 0 to 8 volumes before. Penalties picked on the other people as in simple.py (population: 2 x 2 grid)."""
import sys, numpy as np
from engine import *
N = np.load("/data/rev/nuis.npz"); L = range(0, 9); Y = {r: std(Y0[r]) for r in RUNS}; people = sorted({who(r) for r in RUNS})
def X_(r, S):
    n = len(Y0[r]) + 12; o = []
    for s in S:
        x = N[f"{s}|{r}"].astype(float); x = np.log(x + .02) if s == "fd" else x; x = np.r_[x, np.full(max(0, n - len(x)), x[-1])][:n]; t = np.linspace(-1, 1, n); C = np.c_[np.ones(n), t]; x = x - C @ np.linalg.lstsq(C, x, rcond=None)[0]; x = np.clip(x / (x.std() + 1e-9), -4, 4); o += [np.r_[np.full(k, 0.), x[:n - k]] for k in L]
    X = np.stack(o, 1)[12:]; return X - X.mean(0)
if __name__ == "__main__":
  for name, S in (("heart rate and R wave height (ECG)", ["hr", "ramp"]), ("EEG noise: fast noise, muscle, eyes", ["hf", "mus", "eye"]), ("head displacement (from the fMRI)", ["fd"]), ("ECG + EEG noise", ["hr", "ramp", "hf", "mus", "eye"]), ("ECG + EEG noise + displacement", ["hr", "ramp", "hf", "mus", "eye", "fd"])):
      X = {r: X_(r, S) for r in RUNS}; p = X[RUNS[0]].shape[1]; I = np.eye(p); T = {r: (X[r].T @ X[r], X[r].T @ Y[r]) for r in RUNS}; tot = {q: [sum(T[r][k] for r in RUNS if who(r) == q) for k in (0, 1)] for q in people}
      def w_(out, lam): return np.linalg.solve(sum(tot[q][0] for q in people if q not in out) + lam * I, sum(tot[q][1] for q in people if q not in out))
      def pers(w, K, l2): A = sum(T[j][0] for j in K); b = sum(T[j][1] for j in K); return w + np.linalg.solve(A + l2 * I, b - A @ w)
      def score(q, d, w, l2, donor=None):
          a, b = [], []
          for i in day_of(q, d):
              K = [j for j in day_of(donor or q, 1 - d) if ok_pair(i, j)]
              if K: a.append(r7(X[i] @ w, Y[i])); b.append(r7(X[i] @ pers(w, K, l2), Y[i]))
          return np.mean(a), np.mean(b)
      out = {d: [] for d in (1, 0)}
      for q in TESTED:
          rest = [x for x in TESTED if x != q]; best = max(((lam, l2) for lam in (300., 3000.) for l2 in (300., 1000., 3000., 1e4)), key=lambda g: np.mean([score(x, d, w_({q, x}, g[0]), g[1])[1] for x in rest for d in (0, 1)])); w = w_({q}, best[0])
          for d in (1, 0): a, b = score(q, d, w, best[1]); s = [np.subtract(*score(q, d, w_({q, x}, best[0]), best[1], donor=x)[::-1]) for x in rest]; out[d].append((a, b, np.mean(s)))
      for d in (1, 0): o = np.array(out[d]); print(f"{name}: day {d + 1} population {o[:, 0].mean():.4f}, gain from the own other day {line(o[:, 1] - o[:, 0])} | another person's {o[:, 2].mean():+.4f}", flush=True)
