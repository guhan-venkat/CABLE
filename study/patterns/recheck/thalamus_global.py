"""Early alpha against the thalamus and the global signal, with the heart and the global signal taken out.   python thalamus_global.py maps_SET.npz"""
import sys
import numpy as np
from scipy.stats import t as T
z = np.load(sys.argv[1]); n = len(z["people"]); P = [6, 7, 8, 9, 14, 15, 19, 20, 21]; q = T.ppf(.975, n - 1)
for a in ("raw|real", "heart|real", "body|real", "raw|real_in", "heart|real_in", "body|real_in"):
    if a not in z.files: continue
    M = z[a].astype(float)
    for s, nm in ((5, "thalamus"), (6, "global")):
        if not np.isfinite(M[:, s]).all(): continue
        v = M[:, s][:, P][:, :, [4, 5]][..., 1:5].mean((1, 2, 3)); print(f"{a:14s} alpha early {nm:8s} {np.tanh(v.mean()):+.3f} [{v.mean() - q * v.std(ddof=1) / n ** .5:+.3f}, {v.mean() + q * v.std(ddof=1) / n ** .5:+.3f}] {int((v > 0).sum())}/{n} positive")
