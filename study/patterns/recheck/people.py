"""The NeuroBOLT maps for the 17 development people and the 5 untouched people apart.   python people.py maps_C1a.npz"""
import sys
import numpy as np
from scipy.stats import t as T, spearmanr
z = np.load(sys.argv[1], allow_pickle=True); ppl = [str(p) for p in z['people']]
R, P = z['raw|real'].astype(float), z['raw|pred'].astype(float); post = [6, 7, 8, 9, 14, 15, 19, 20, 21]
c = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]
def show(idx, tag):
    n = len(idx); out = [round(float(c(P[idx, j].mean(0), R[idx, j].mean(0))), 2) for j in range(7)]; q = T.ppf(.975, n - 1)
    f = lambda M, j, b, w: M[idx][:, j][:, post][:, :, b][..., w].mean((1, 2, 3)); ci = lambda v: f"{v.mean():+.3f} [{v.mean() - q * v.std(ddof=1) / n ** .5:+.3f}, {v.mean() + q * v.std(ddof=1) / n ** .5:+.3f}]"
    print(tag, n, 'people | model map against measured map, 7 signals', out); print('   measured: alpha-cuneus late', ci(f(R, 0, [4, 5], [5, 6, 7, 8])), '| alpha-thalamus early', ci(f(R, 5, [4, 5], [1, 2, 3, 4])), '| theta-global early', ci(f(R, 6, [1, 2], [1, 2, 3, 4])), '| delta-global early', ci(f(R, 6, [0], [1, 2, 3, 4])))
un = ['sub07', 'sub11', 'sub16', 'sub18', 'sub21']; iu = np.array([i for i, p in enumerate(ppl) if p in un]); idv = np.array([i for i, p in enumerate(ppl) if p not in un])
show(np.arange(len(ppl)), 'all'); show(idv, 'development'); show(iu, 'untouched')
al = z['alert']; g = R[:, 6][:, post][:, :, [1, 2]][..., [1, 2, 3, 4]].mean((1, 2, 3))
for nm, i in (('all', np.arange(len(ppl))), ('development', idv), ('untouched', iu)): r = spearmanr(al[i], g[i]); print('theta-global early against alertness,', nm, len(i), 'people: rho', round(float(r[0]), 2), 'p', round(float(r[1]), 4))
