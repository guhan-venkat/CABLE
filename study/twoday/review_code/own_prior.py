"""Own data alone, without the population model, with other prior variances. Predictions of the members averaged.   python own_prior.py m11,m01,m12"""
import sys, time, numpy as np
from engine import *
ms = sys.argv[1].split(","); OWN = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3); P = {}; t0 = time.time()
for m in ms:
    Z = np.load(f"/data/rev/Z/{m}.npz")
    for k in range(6):
        F = Fold(Z, k)
        for q in sorted(F.out):
            for d in (1, 0):
                cache = {}
                for i in day_of(q, d):
                    K = tuple(j for j in day_of(q, 1 - d) if ok_pair(i, j))
                    if not K: continue
                    if K not in cache: S = [F.stat(j) for j in K]; S = [([sum(s[0][j].astype(np.float64) for s in S) for j in range(7)], [sum(s[1][j] for s in S) for j in range(7)])]; cache[K] = {"day": F.weights(S)} | {o: F.weights(S, own=o) for o in OWN} | {"pop": F.w}
                    for a, W in cache[K].items(): P[a, i] = P.get((a, i), 0) + F.G[i] @ W / len(ms)
            F.forget()
    print(m, round(time.time() - t0), "s", flush=True)
g = lambda a, d: np.array([np.mean([r7(P[a, i], Y0[i]) for i in day_of(q, d) if (a, i) in P]) for q in TESTED])
for o in OWN:
    for d in (1, 0): print(f"own data alone, prior {o:g}, day {d + 1}: r {g(o, d).mean():.4f}, minus population {line(g(o, d) - g('pop', d))} | own other day with population minus this {line(g('day', d) - g(o, d))}", flush=True)
print("DONE", flush=True)
