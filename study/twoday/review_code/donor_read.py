"""Reads donors_*.npz: is a person's own other day better than the days of the 15 others, and could the main number come from a random assignment of donors?   python donor_read.py m11,m01,m12"""
import sys, numpy as np
from engine import *
ms = sys.argv[1].split(","); Z = [np.load(f"/data/rev/out/donors_{m}.npz") for m in ms]; mean = lambda k: np.mean([z[k].astype(float) for z in Z], 0); keys = set(Z[0].files)
for d in (1, 0):
    M = np.full((16, 16), np.nan)                                                 # person predicted x donor, gain over the population model without that donor
    for a, p in enumerate(TESTED):
        for b, q in enumerate(TESTED):
            L = [i for i in day_of(p, d) if f"{q}|{i}" in keys]
            if L: M[a, b] = np.mean([r7(mean(f"{q}|{i}"), Y0[i]) - r7(mean(f"pop-{q}|{i}"), Y0[i]) for i in L])
    own = np.diag(M); off = np.array([np.mean(np.delete(M[a], a)) for a in range(16)]); rank = [1 + int((np.delete(M[a], a) > M[a, a]).sum()) for a in range(16)]
    print(f"members {ms}, day {d + 1} predicted: own day {line(own)}\n   mean of the 15 other donors {line(off)}   share of single wrong donors that help {np.mean(np.delete(M.ravel(), np.arange(16) * 17) > 0):.2f}\n   own minus others {line(own - off)}\n   rank of the own day among 16 donors {rank}: best in {sum(r == 1 for r in rank)}, in the first three in {sum(r <= 3 for r in rank)}")
    rng = np.random.default_rng(0); N = 200000; c = 0; mx = -9
    for _ in range(N // 1000):
        X = np.array([rng.permutation(16) for _ in range(1000)]); v = M[np.arange(16)[None], X].mean(1); c += int((v >= own.mean() - 1e-12).sum()); mx = max(mx, v.max())
    print(f"   donors given to people at random, {N} draws: mean gain {M.mean():+.4f}, largest {mx:+.4f}, share at or above the own {own.mean():+.4f}: {c / N:.6f}")
    print("   best single donor for all (mean over people):", {TESTED[b]: round(float(np.mean(np.delete(M[:, b], b))), 3) for b in np.argsort(-np.array([np.mean(np.delete(M[:, b], b)) for b in range(16)]))[:4]}); np.save(f"/data/rev/out/donor_matrix_day{d + 1}.npy", M)
