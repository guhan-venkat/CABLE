"""UCL set, EEG only. How much heartbeat is left?  1 heartbeat-locked average, peak to peak, uV (median channel; chance = marks moved at random)
2 band power by time after the mark: (highest - lowest) / mean over 8 phases of the heart cycle, median channel; chance = marks moved by whole random shifts
For: before the step, the authors' export, the rebuilt 21-beat average, the ds003768 step (mean + 3 components).     python leftover.py PROCS"""
import json, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "2")
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np
def beat(x, r):
    """heartbeat-locked average, peak to peak in uV from 0.2 s before to 0.6 s after the mark, and the same for marks moved at random (20 draws)"""
    r = r[(r >= 300) & (r < x.shape[1] - 450)]; g = np.random.default_rng(0); p = lambda q: np.ptp(np.mean([x[:, k - 50:k + 150] for k in q], 0), axis=1); return p(r), np.mean([p(r + g.integers(-150, 150, len(r))) for _ in range(20)], 0)
def left(x, r, m, g):
    """both measures for one version of the scan, each followed by its chance level. r: marks in the scan, m: median interval, g: random numbers"""
    from heart import bp
    p, p0 = beat(x, r); o = [round(float(np.median(p)), 2), round(float(np.median(p0)), 2)]
    for lo, hi in ((4, 8), (8, 13)):
        y = bp(x, lo, hi) ** 2; e = np.linspace(0, m, 9).astype(int); y = np.minimum(y, np.percentile(y, 99.5, axis=1, keepdims=True))
        def depth(q): q = q[q + m < y.shape[1]]; P = np.stack([np.mean([y[:, k + e[j]:k + e[j + 1]].mean(1) for k in q], 0) for j in range(8)], 1); return float(np.median((P.max(1) - P.min(1)) / P.mean(1)))
        o += [round(depth(r), 3), round(float(np.mean([depth(np.sort(g.integers(0, y.shape[1] - m, len(r)))) for _ in range(5)])), 3)]
    return o
def one(i):
    import ucl; from before import DIR; from heart import aas, obs, DELAY, FS; from scipy.signal import butter, sosfiltfilt
    n, X, v, r = ucl.export(i); a = v[0]; T = X.shape[1]; b = min(a + 162000, T); lk = ucl.used(i)
    z = np.load(f"{DIR}/before/{i}.npz")["x"].astype(float)[lk][:, :T]; f = butter(4, [.5, 35], btype="band", fs=FS, output="sos"); B, E = sosfiltfilt(f, z, axis=1), sosfiltfilt(f, X[lk], axis=1); S = {"before": B, "authors": E, "rebuilt": aas(B, r, round(DELAY[i] * FS))[0], "obs": obs(B, r)[0]}
    rin = r[(r > a + 400) & (r < b - 400)] - a; m = int(np.median(np.diff(r))); g = np.random.default_rng(0); return json.dumps(dict(id=i, **{k: left(x[:, a:b], rin, m, g) for k, x in S.items()}))
if __name__ == "__main__":
    import multiprocessing as mp, ucl
    R = []
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=1) as p:
        for l in p.imap(one, ucl.IDS): R.append(json.loads(l)); print(l, flush=True)
    print("median over people: locked average uV, its chance | theta power by heart phase, chance | alpha, chance"); [print(f"{k:8s}", np.median([d[k] for d in R], 0).round(3).tolist(), "highest", np.max([d[k] for d in R], 0).round(3).tolist()) for k in ("before", "authors", "rebuilt", "obs")]
