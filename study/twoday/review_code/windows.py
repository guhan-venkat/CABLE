"""Does the gain live in one part of the EEG window only? Everything fitted again with the EEG of a part of the 0.8 to 24 s window.   python windows.py MEMBER"""
import sys, time, numpy as np
from engine import *
m = sys.argv[1]; Z = np.load(f"/data/rev/Z/{m}.npz"); t0 = time.time()
for name, lags in (("0.8 to 4.0 s", np.arange(1, 6)), ("4.8 to 24 s", np.arange(6, 31)), ("4.8 to 8.8 s", np.arange(6, 12)), ("8.8 to 24 s", np.arange(11, 31))):
    v = {}
    for k in range(6):
        F = Fold(Z, k, lags=lags); people = sorted(F.out)
        for q in people:
            q2 = people[(people.index(q) + 1) % len(people)]
            for d in (1, 0):
                cache = {}
                for i in day_of(q, d):
                    K = tuple(j for j in day_of(q, 1 - d) if ok_pair(i, j)); W = tuple(j for j in day_of(q2, 1 - d) if ok_pair(i, j))
                    if not K: continue
                    for L in (K, W):
                        if L and L not in cache: cache[L] = F.weights([F.stat(j) for j in L])
                    v.setdefault(("pop", d, q), []).append(r7(F.G[i] @ F.w, Y0[i])); v.setdefault(("day", d, q), []).append(r7(F.G[i] @ cache[K], Y0[i]))
                    if W: v.setdefault(("sham", d, q), []).append(r7(F.G[i] @ cache[W], Y0[i]))
        F.forget()
    x = {(a, d): np.array([np.mean(v[a, d, q]) for q in TESTED]) for a in ("pop", "day", "sham") for d in (0, 1)}
    for d in (1, 0): print(f"{m} EEG {name} before the volume, day {d + 1}: population {x['pop', d].mean():.4f}  gain {line(x['day', d] - x['pop', d])} | another person's day {np.mean(x['sham', d] - x['pop', d]):+.4f}   {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
