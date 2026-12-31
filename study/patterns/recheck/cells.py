"""How many cells pass the false discovery rate once the global signal is out, by signal and arm?   python cells.py maps_SET.npz"""
import sys
import numpy as np
from scipy.stats import t as T
z = np.load(sys.argv[1]); SIG = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]; D = z["delay"]; n = len(z["people"])
from own import CH
for a in ("raw|real_in", "raw|pred_in", "body|real_in", "raw|left"):
    if a not in z.files: continue
    M = z[a].astype(np.float64); print(a)
    for j, s in enumerate(SIG):
        m = M[:, j]
        if not np.isfinite(m).all(): continue
        t = m.mean(0) / (m.std(0, ddof=1) / np.sqrt(n)); p = 2 * T.sf(np.abs(t), n - 1); o = np.sort(p.ravel()); k = np.nonzero(o <= .05 * np.arange(1, o.size + 1) / o.size)[0]; N = 0 if not len(k) else int((p <= o[k[-1]]).sum()); i = np.unravel_index(np.argmax(np.abs(t)), t.shape)
        print(f"  {s:10s} cells that pass {N:5d} of {o.size} ({N / o.size:.4f}); strongest t {t[i]:+.1f} at {CH[i[0]]}, {1 + 2 * i[1]}-{3 + 2 * i[1]} Hz, {D[i[2]]:.2f} s, r {np.tanh(m.mean(0)[i]):+.3f}; smallest p x 17,732 = {o[0] * o.size:.3f}")
