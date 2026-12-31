"""Whose day helps? Every tested person is predicted with the other day of every tested person (16 donors, one of them the person). A donor who is a training person is first taken out of the population model.
python donors.py MEMBER   -> /data/rev/out/donors_{m}.npz with predictions p|donor|run"""
import sys, time, numpy as np
from engine import *
m = sys.argv[1]; Z = np.load(f"/data/rev/Z/{m}.npz"); t0 = time.time(); P = {}
for k in range(6):
    F = Fold(Z, k); prior = np.linalg.inv(1e-3 * (F.C + .3 * np.eye(F.d)))
    for q in TESTED:                                                          # donor
        w = F.without(q)
        for d in (1, 0):
            D = day_of(q, 1 - d); S = {j: F.stat(j) for j in D}; cache = {}
            for p in sorted(F.out):
                for i in day_of(p, d):
                    K = tuple(j for j in D if ok_pair(i, j))
                    if not K: continue
                    if K not in cache:
                        T = np.empty_like(w)
                        for s in range(7): A = sum(S[j][0][s].astype(np.float64) for j in K); b = sum(S[j][1][s] for j in K); T[:, s] = w[:, s] + cho_solve(cho_factor(A + prior, lower=True), b - A @ w[:, s])
                        cache[K] = T
                    P[f"{q}|{i}"] = (F.G[i] @ cache[K]).astype(np.float32); P[f"pop-{q}|{i}"] = (F.G[i] @ w).astype(np.float32)
            F.forget()
    print(m, "fold", k, round(time.time() - t0), "s", flush=True)
np.savez(f"/data/rev/out/donors_{m}.npz", **P); print("DONE", flush=True)
