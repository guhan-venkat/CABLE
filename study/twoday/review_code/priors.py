"""Do the locked prior variances matter? Personal step with other t2, and own data alone with other priors.   python priors.py MEMBER"""
import sys, time, numpy as np
from engine import *
m = sys.argv[1]; Z = np.load(f"/data/rev/Z/{m}.npz"); t0 = time.time(); v = {}; T2 = (2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2); OWN = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
for k in range(6):
    F = Fold(Z, k)
    for q in sorted(F.out):
        for d in (1, 0):
            cache = {}
            for i in day_of(q, d):
                K = tuple(j for j in day_of(q, 1 - d) if ok_pair(i, j))
                if not K: continue
                if K not in cache:
                    S = [F.stat(j) for j in K]; S = [([sum(s[0][j].astype(np.float64) for s in S) for j in range(7)], [sum(s[1][j] for s in S) for j in range(7)])]; cache[K] = {("t2", t): F.weights(S, t2=t) for t in T2} | {("own", o): F.weights(S, own=o) for o in OWN}
                p0 = r7(F.G[i] @ F.w, Y0[i])
                for a, W in cache[K].items(): v.setdefault((a, d, q), []).append(r7(F.G[i] @ W, Y0[i]) - p0)
        F.forget()
    print(m, "fold", k, round(time.time() - t0), "s", flush=True)
for a in [("t2", t) for t in T2] + [("own", o) for o in OWN]:
    x = {d: np.array([np.mean(v[a, d, q]) for q in TESTED]) for d in (0, 1)}; print(f"{m} {a[0]} {a[1]:g}: day 2 {line(x[1])} | day 1 {line(x[0])}", flush=True)
print("DONE", flush=True)
