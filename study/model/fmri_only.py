"""Fills from the surrounding fMRI alone, the rivals of the gap test. Same splits, hidden volumes and rule as fill.py: start from unfiltered volumes, fill, filter the completed scan, keep the hidden volumes.

    python fmri_only.py SET OUTDIR PROCS [splits: all or a,b] [val: tv|to]          TASKS, GAPS, SPARSE and MOTION as in fill.py

    line    straight line between the nearest known volumes
    cubic   cubic spline through all known volumes; before the first and after the last one the nearest value (nilearn `clean`, XCP-D default)
    lomb    Lomb-Scargle fill of Power et al. 2014 in the version of XCP-D: linear trend out, sines and cosines at 1/(4T), 2/(4T), ... n/(2T) fitted one by one, sum rescaled to the SD of the known volumes, trend back. Not for `sparse`: with evenly spaced volumes its higher frequencies are not defined
    plain   conditional mean of a stationary Gaussian process, one signal at a time; autocovariance from the training people's fMRI
    joint   the same for all signals together: autocovariances and lagged covariances between the signals, the latter shrunk by .3 (chosen on the 17 development people; the best of ten fills there for gaps of 20 volumes)"""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
from fill import *
from scipy.interpolate import CubicSpline
SHRINK, NUGGET = .3, 1e-3
def cross(res):
    """lags x signals x signals: mean over scans of cov(y_i(t + lag), y_j(t)), tapered like acov, terms between signals shrunk"""
    n = min(len(r) for r in res); C = 0
    for r in res: f = np.fft.rfft(r - r.mean(0), 2 * len(r), axis=0); C = C + np.fft.irfft(f[:, :, None] * np.conj(f[:, None, :]), axis=0)[:n] / len(r) / len(res)
    q = C.shape[1]; return C * np.maximum(0, 1 - np.arange(n) / NL)[:, None, None] * ((1 - SHRINK) + SHRINK * np.eye(q))
def joint(C, O, M, y):
    q = y.shape[1]; C = np.concatenate([C, np.zeros((max(0, 1 + int(max(O.max(), M.max())) - len(C)), q, q))])
    def block(a, b): d = a[:, None] - b[None]; g = C[np.abs(d)]; g = np.where((d >= 0)[..., None, None], g, np.swapaxes(g, 2, 3)) + FREE * np.eye(q); return g.transpose(0, 2, 1, 3).reshape(len(a) * q, len(b) * q)
    K = block(O, O); K[np.diag_indices_from(K)] += NUGGET; return (block(M, O) @ cho_solve(cho_factor(K, lower=True, overwrite_a=True, check_finite=False), y.ravel(), check_finite=False)).reshape(len(M), q)
def lomb(O, M, y):
    b = np.polyfit(O, y, 1); r = y - (O[:, None] * b[0] + b[1]); T = O[-1] - O[0]; n = len(O); w = 2 * np.pi * np.arange(1, 2 * n + 1) / (4 * T); tau = np.arctan2(np.sin(2 * w[:, None] * O).sum(1), np.cos(2 * w[:, None] * O).sum(1)) / (2 * w); a = w[:, None] * (O[None] - tau[:, None]); c, s = np.cos(a), np.sin(a)
    A, B = (c @ r) / (c ** 2).sum(1)[:, None], (s @ r) / (s ** 2).sum(1)[:, None]; f = lambda t: np.cos(w[None] * (t[:, None] - tau[None])) @ A + np.sin(w[None] * (t[:, None] - tau[None])) @ B; k = f(O); return f(M) * (r.std(0) / k.std(0)) + M[:, None] * b[0] + b[1]
def cubic(O, M, y): return CubicSpline(O, y)(np.clip(M, O[0], O[-1]))
def job(a):
    set_, val, sps, out = a; runs = runs_of(set_, ["cf2"]); t0 = time.time(); S = splits_of(set_, runs, val)
    for sp in sps:
        p = Path(out) / f"{sp}.npz"
        if p.exists(): continue
        tr, te = S[sp]; tr_s = runs[te[0]]["tr"]; lp = butter(5, .15 / (.5 / tr_s), "low"); Yr = {i: runs[i]["Yraw"].astype(np.float64) for i in tr + te}; Z = [zs(Yr[i][FIRST:]) for i in tr]; S0, C = acov(Z), cross(Z); P = {}
        for i in te:
            nm = runs[i]["run"]; yf = runs[i]["Ynb"][FIRST:].astype(np.float64); yr = Yr[i]; N, nf = yf.shape; al = np.arange(N); b0 = filtfilt(*lp, yr, axis=0)[FIRST:]; unit = np.array([np.polyfit(b0[:, s], yf[:, s], 1) for s in range(nf)]); nil = np.zeros((N, 1)); mu = np.zeros((N, nf))
            for t, sizes in (("gap", GAPS), ("sparse", SPARSE), ("motion", MOTION)):
                for q in sizes if t in TASKS else []:
                    if t == "gap" and q * 3 > N: continue
                    for M in [al[(al // q) % 2 == b] for b in (0, 1)] if t == "gap" else [moved(nm, N, q)] if t == "motion" else [al[al % q != 0]]:
                        O = np.setdiff1d(al, M); y = yr[FIRST:][O]; c, s = y.mean(0), y.std(0) + 1e-9; y = (y - c) / s
                        for arm, h in (("line", np.stack([np.interp(M, O, y[:, k]) for k in range(nf)], 1)), ("cubic", cubic(O, M, y)), *([("lomb", lomb(O, M, y))] if t != "sparse" else []), ("plain", krige([(i, O, mu[O], nil[O], y)], (i, M, mu[M], nil[M]), S0)), ("joint", joint(C, O, M, y))):
                            x = np.zeros((N, nf)); x[O] = y; x[M] = h; P.setdefault(f"{t}|{q}|{arm}|-|{nm}", np.full((N, nf), np.nan))[M] = filtfilt(*lp, np.concatenate([yr[:FIRST], x * s + c]), axis=0)[FIRST:][M] * unit[:, 0] + unit[:, 1]
        p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp.npz"); np.savez(tmp, **{k: np.asarray(v, np.float32) for k, v in P.items()}); os.replace(tmp, p)
    return sps, round(time.time() - t0)
if __name__ == "__main__":
    import multiprocessing as mp
    set_, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); only = None if len(sys.argv) < 5 or sys.argv[4] == "all" else sys.argv[4].split(","); val = sys.argv[5] if len(sys.argv) > 5 else "tv"; runs = runs_of(set_, ["cf2"]); sps = [s for s in splits_of(set_, runs, val) if not only or s in only]
    with mp.get_context("spawn").Pool(procs) as pool:
        for x in pool.imap_unordered(job, [(set_, val, sps[i::procs], out) for i in range(min(procs, len(sps)))]): print(x, flush=True)
    print("DONE", set_, len(sps), "splits")
