"""Channel covariances of two recordings from two sites, before and after whitening with the recording's own past, for the overview figure.
    python export_alignment.py OUT.json CROSS_FOLDER [BAND]       CROSS_FOLDER/{nb,ucl}/{run}.npz as written by controls/eegs.py: V = windows x 7 bands x upper triangle of 26 x 26 (average reference)
Before: mean over the scan, brought to a trace of 26. After: every window whitened with the mean of all earlier windows (from 60 s on), then the same mean."""
import json, sys; import numpy as np
OUT, X, B = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3; BANDS = [(1, 4), (4, 8), (8, 10), (10, 13), (13, 20), (20, 30), (30, 45)]; IU = np.triu_indices(26); I = np.eye(26); res = dict(band=BANDS[B], recordings=[])
def full(v): M = np.zeros((len(v), 26, 26)); M[:, IU[0], IU[1]] = v; M[:, IU[1], IU[0]] = v; return M
def inv_half(R): w, V = np.linalg.eigh(R + 1e-3 * np.trace(R) / 26 * I); return (V / np.sqrt(w)) @ V.T
for set_, run, name in (("nb", "sub21-scan01", "development data"), ("ucl", "sub-32-run1", "UCL")):
    z = np.load(f"{X}/{set_}/{run}.npz"); ok = z["ok"]; C = full(z["V"][:, B].astype(float))[ok]; S = np.cumsum(C, 0); before = C.mean(0); after = np.mean([(W := inv_half(S[t - 1] / t)) @ C[t] @ W for t in range(75, len(C))], 0); unit = lambda M: M * 26 / np.trace(M)
    a, b = unit(before), unit(after); d = lambda M: M - np.diag(np.diag(M)); print(run, len(C), "windows; mean size off the diagonal before", round(float(np.abs(d(a)).mean()), 3), "after", round(float(np.abs(d(b)).mean()), 3), "; diagonal before", np.diag(a).min().round(2), np.diag(a).max().round(2), "after", np.diag(b).min().round(2), np.diag(b).max().round(2)); res["recordings"].append(dict(run=run, name=name, before=a.round(3).tolist(), after=b.round(3).tolist()))
x, y = [np.array(q["before"]) for q in res["recordings"]]; u, v = [np.array(q["after"]) for q in res["recordings"]]; print("difference between the two recordings (Frobenius norm): before", round(float(np.linalg.norm(x - y)), 2), "after", round(float(np.linalg.norm(u - v)), 2)); json.dump(res, open(OUT, "w"))
