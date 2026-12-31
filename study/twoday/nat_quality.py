"""Quality numbers of the cleaned EEG, EEG only.   python nat_quality.py PROCS REGEX OUT.csv        (measures of the colleague's quality768.py, for 61 channels and 38 slices)
 first, second, last  loudness (1-45 Hz) of these volumes over the median volume, median channel
 locked   power at multiples of 1/2.1 Hz over power half way between them, 2 to 45 Hz (1 = nothing locked to the volume; below 1 = taken out along with the template)
 s18 s36  power within .25 Hz of the slice rate and its double over the power .6 to 2 Hz next to it (after our notch, which is .3 Hz to each side)
 heart_*  share of delta, theta, alpha, beta power that comes and goes with the heartbeat (1 - quietest quarter / mean, less the same at random times), median channel; h90: 90% channel, worst band
 rms_*    loudness in uV, median channel;   over500: share of 2 s windows with a sample beyond 500 uV in any channel;   alpha: 8-12 Hz over the mean of 4-7 and 14-20 Hz at O1 O2 Oz;   low, high: least and most loud channel over the median channel
 n_bad    channels rebuilt by splines, and which"""
import csv, json, os, re, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
sys.path.insert(0, str(Path(__file__).resolve().parent)); import runs as N
B = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30)); bp = lambda x, lo, hi, n=4: sosfiltfilt(butter(n, [lo, hi], "band", fs=250, output="sos"), x, axis=-1); E = Path(os.environ.get("NAT_EEG", "/data/nat/eeg"))
def comes_and_goes(v, r, seed=0, ns=5):
    rng = np.random.default_rng(seed); rr = np.median(np.diff(r)); p = np.cumsum(np.c_[np.zeros(len(v)), v ** 2], 1); r = r[(r > 200) & (r < v.shape[1] - 700)]
    def depth(b): e = np.round(b[:, None] + 34 + np.arange(13) * rr / 12).astype(int); q = ((p[:, e[:, 1:]] - p[:, e[:, :-1]]) / (e[:, 1:] - e[:, :-1])).mean(1); return 1 - np.sort(q, 1)[:, :3].mean(1) / q.mean(1)
    return depth(r) - np.mean([depth(r + rng.uniform(-rr / 2, rr / 2, len(r))) for _ in range(ns)], 0)
def one(run):
    try:
        z = np.load(E / f"{run}.npz"); names = [str(c) for c in z["channels"]]; x = z["eeg"].astype(float) * 1e6; r = z["rpeaks"] * 250; C = len(x); nv = x.shape[1] // 525; x = x[:, :nv * 525]; v = bp(x, 1, 45); vol = np.sqrt((v.reshape(C, nv, 525) ** 2).mean(2)); rel = np.median(vol / np.median(vol, 1, keepdims=True), 0); mid = slice(1050, -1050); y = x[:, mid]
        o = dict(run=run, first=rel[0], second=rel[1], last=rel[-1]); f, P = welch(y, fs=250, nperseg=5250, noverlap=2625); k = np.arange(5, 95); o["locked"] = np.median(np.mean(P[:, k * 10] / (.5 * (P[:, k * 10 + 5] + P[:, k * 10 - 5])), 1))
        for t, c in (("s18", 38 / 2.1), ("s36", 76 / 2.1)): o[t] = np.median(P[:, np.abs(f - c) < .25].mean(1) / P[:, (np.abs(f - c) > .6) & (np.abs(f - c) < 2)].mean(1))
        sd = v[:, mid].std(1); m = np.median(sd); h9 = []
        for b, (lo, hi) in B.items(): w = bp(y, lo, hi); e = comes_and_goes(w, r - 1050); o["heart_" + b] = np.median(e); h9.append(np.quantile(e, .9)); o["rms_" + b] = np.median(w.std(1))
        o["h90"] = max(h9); o["rms_gamma"] = np.median(bp(y, 31, 45).std(1)); w = x[:, :x.shape[1] // 500 * 500].reshape(C, -1, 500); o["over500"] = (np.abs(w).max(2) > 500).any(0).mean(); f3, P3 = welch(y, fs=250, nperseg=1024); g = lambda lo, hi: P3[:, (f3 >= lo) & (f3 < hi)].mean(1); oc = [names.index(c) for c in ("O1", "O2", "Oz")]
        o["alpha"] = np.median(g(8, 12)[oc] / (.5 * (g(4, 7)[oc] + g(14, 20)[oc]))); o["low"], o["high"] = sd.min() / m, sd.max() / m; o["n_bad"], o["bad"] = len(z["bad"]), " ".join(z["bad"]); o["bpm"] = 60 / np.median(np.diff(z["rpeaks"]))
        return {a: (round(float(c), 3) if not isinstance(c, (str, int)) else c) for a, c in o.items()}
    except Exception as e: return dict(run=run, error=repr(e)[:200])
if __name__ == "__main__":
    from multiprocessing import Pool
    F = [p.stem for p in sorted(E.glob("nat*.npz")) if re.search(sys.argv[2], p.stem) and ".part" not in p.name]
    with Pool(int(sys.argv[1])) as p: O = p.map(one, F, chunksize=1)
    K = list(max(O, key=len)); w = csv.DictWriter(open(sys.argv[3], "w"), K + ["error"], restval=""); w.writeheader(); w.writerows(O)
    num = [k for k in K if k not in ("run", "bad")]; A = {k: np.array([o[k] for o in O if k in o], float) for k in num}
    print(len(O), "runs", sum("error" in o for o in O), "errors"); [print(f"{k:12s} median {np.median(a):7.3f}   10% {np.quantile(a, .1):7.3f}   90% {np.quantile(a, .9):7.3f}   max {a.max():8.3f} {[o for o in O if k in o][int(a.argmax())]['run']}") for k, a in A.items()]
