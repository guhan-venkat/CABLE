"""V4 of the protocol: how far a person's covariances lie from those of the training people.
    python distance.py SET OUT.json          SET as in cablea.py; cross-spectra of eegs.py in WORK/cross (key mv: mean covariance of each of the seven bands, average reference)
Affine-invariant distance (root of the summed squared logarithms of the generalized eigenvalues) between the mean covariance of a person's runs and that of the training runs, mean over the seven bands. Average-referenced
covariances have rank 25: both are taken into the 25 dimensions orthogonal to the common average. `shape`: the same after both matrices have been scaled to the same trace."""
import json, os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import numpy as np, arms, eegs
from scipy.linalg import eigh
U = np.linalg.svd(np.ones((1, 26)))[2][1:].T                                     # the 25 dimensions orthogonal to the common average
def dist(A, B): f = lambda M: U.T @ M @ U; return float(np.sqrt((np.log(eigh(f(A), f(B), eigvals_only=True)) ** 2).sum()))
if __name__ == "__main__":
    set_, out = sys.argv[1:3]; runs = arms.RUNS(set_, ["cf2"]); mv = [np.load(eegs.WORK / "cross/{}/{}.npz".format(*arms.key(r)))["mv"].astype(float) for r in runs]; O = {}
    for sp, (tr, te) in arms.SPLITS(set_, runs, "to").items():
        B = np.mean([mv[i] for i in tr], 0)
        for u in sorted({runs[i]["sub"] for i in te}): A = np.mean([mv[i] for i in te if runs[i]["sub"] == u], 0); O.setdefault(str(u), []).append((np.mean([dist(a, b) for a, b in zip(A, B)]), np.mean([dist(a / np.trace(a), b / np.trace(b)) for a, b in zip(A, B)])))
    json.dump({u: dict(distance=float(np.mean([x[0] for x in v])), shape=float(np.mean([x[1] for x in v]))) for u, v in O.items()}, open(out, "w")); print(set_, len(O), "people", "distance", np.round(np.percentile([np.mean([x[0] for x in v]) for v in O.values()], [0, 25, 50, 75, 100]), 2), "shape", np.round(np.percentile([np.mean([x[1] for x in v]) for v in O.values()], [0, 25, 50, 75, 100]), 2))
