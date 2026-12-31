"""Would rebuild.py have noticed a fault? Member m11, fold 0: the same predictions with four faults put in on purpose, against the saved ones."""
import numpy as np
from engine import *
Z = np.load("/data/rev/Z/m11.npz"); S = np.load("/data/nat/model/cal/parts/nat0__m11.npz"); F = Fold(Z, 0); v = {}
def add(n, p, key, r0, r1): q = S[key].astype(float); v.setdefault(n, []).append((np.abs(p - q).max() / q.std(), 1 - min(np.corrcoef(p[:, j], q[:, j])[0, 1] for j in range(7)), r1 - r0))
for q in sorted(F.out):
    G = Fold(Z, 0, people_out=set(F.out) - {q})
    for d in (1, 0):
        for i in day_of(q, d):
            O = [j for j in day_of(q, 1 - d)]; K = [j for j in O if ok_pair(i, j)]; H = [j for j in day_of(q, d) if j != i]
            if not K: continue
            base = r7(S[f"day|{i}"].astype(float), Y0[i]); w = F.weights([F.stat(j) for j in K]); add("no fault", F.G[i] @ w, f"day|{i}", base, r7(F.G[i] @ w, Y0[i]))
            w = G.weights([G.stat(j) for j in K]); add("the person is also a training person", G.G[i] @ w, f"day|{i}", base, r7(G.G[i] @ w, Y0[i]))
            if len(O) > len(K): w = F.weights([F.stat(j) for j in O]); add("runs of the same film or task of the other day known", F.G[i] @ w, f"day|{i}", base, r7(F.G[i] @ w, Y0[i]))
            w = F.weights([F.stat(j) for j in K] + [F.stat(H[0])]); add("one run of the test day known as well", F.G[i] @ w, f"day|{i}", base, r7(F.G[i] @ w, Y0[i]))
            w = F.weights([F.stat(j) for j in K] + [F.stat(i)]); add("the tested run itself known", F.G[i] @ w, f"day|{i}", base, r7(F.G[i] @ w, Y0[i]))
    F.forget()
for n, x in v.items(): x = np.array(x); print(f"{n:55s} {len(x):3d} runs: largest difference from the saved prediction, median {np.median(x[:, 0]):.1e} SD, smallest {x[:, 0].min():.1e} SD; 1 - r median {np.median(x[:, 1]):.1e}; r changes by {x[:, 2].mean():+.3f}")
