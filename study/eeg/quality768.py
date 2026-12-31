"""Quality numbers of one cleaned ds003768 file (old or new cleaning, same rules for both).  EEG only.
   python quality768.py OUT.jsonl PROCS BEATDIR FILE...      BEATDIR: folder of the new files, whose R times and pump rates are used for every version ("-": take them from the file itself)
 first, last, second   loudness (1-45 Hz) of the first, last and second volume over the median volume, median channel
 locked                power at multiples of 1/2.1 Hz over power half way between them, 2 to 45 Hz (1 = nothing locked to the volume; below 1 = taken out along with the template)
 slice                 the same at 16.67, 33.33 and 50 Hz
 pump                  share of 13-30 and 31-45 Hz power that sits in the cold-head lines
 beat                  loudness in uV of the average beat, 0 to 600 ms after the R wave, median channel (the measure of Marino et al. 2018 is this number after cleaning over the one before)
 heart                 share of delta, theta, alpha, beta power that comes and goes with the heartbeat (1 - quietest quarter / mean, less the same at random times): median channel, 90% channel
 rms                   delta, theta, alpha, beta, 31-45 Hz loudness in uV, median channel, without the first and last two volumes
 over500               share of 2 s windows with a sample beyond 500 uV in any channel;  alpha: 8-12 Hz over the mean of 4-7 and 14-20 Hz, O1 O2 Oz;  low: least loud channel over the median channel, high: loudest"""
import sys, os, json, re
import numpy as np
from multiprocessing import Pool
from scipy.signal import butter, sosfiltfilt, welch
B = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30)); bp = lambda x, lo, hi, n=4: sosfiltfilt(butter(n, [lo, hi], "band", fs=250, output="sos"), x, axis=-1)
def comes_and_goes(v, r, seed=0, ns=10):
    """v: channels x time, one band; r: beats in samples."""
    rng = np.random.default_rng(seed); rr = np.median(np.diff(r)); p = np.cumsum(np.c_[np.zeros(len(v)), v ** 2], 1); r = r[(r > 200) & (r < v.shape[1] - 700)]
    def depth(b): e = np.round(b[:, None] + 34 + np.arange(13) * rr / 12).astype(int); q = ((p[:, e[:, 1:]] - p[:, e[:, :-1]]) / (e[:, 1:] - e[:, :-1])).mean(1); return 1 - np.sort(q, 1)[:, :3].mean(1) / q.mean(1)
    return depth(r) - np.mean([depth(r + rng.uniform(-rr / 2, rr / 2, len(r))) for _ in range(ns)], 0)
def quality(x, r, f0, nv):
    """x: 30 x n in uV, first sample on the first trigger; r: R times in samples; f0: pump rate."""
    n = min(x.shape[1], nv * 525); nv = n // 525; x = x[:, :nv * 525].astype(float); v = bp(x, 1, 45); vol = np.sqrt((v.reshape(30, nv, 525) ** 2).mean(2)); rel = np.median(vol / np.median(vol, 1, keepdims=True), 0); mid = slice(1050, -1050); y = x[:, mid]; o = dict(first=rel[0], second=rel[1], last=rel[-1])
    f, P = welch(y, fs=250, nperseg=5250, noverlap=2625); h = np.arange(len(f)); near = lambda g, w: np.abs(g - np.round(g / f0) * f0) < w; k = np.arange(5, 95); k = k[~near(f[k * 10], .12) & ~near(f[np.minimum(k * 10 + 5, len(f) - 1)], .12)]
    o["locked"] = float(np.median(np.mean(P[:, k * 10] / (.5 * (P[:, k * 10 + 5] + P[:, k * 10 - 5])), 1))); s = np.array([350, 700, 1050]); o["slice"] = [round(float(np.median(P[:, j] / P[:, [j - 5, j + 5]].mean(1))), 2) for j in s]
    f2, P2 = welch(y, fs=250, nperseg=25000, noverlap=12500); d = np.abs(f2 - np.round(f2 / f0) * f0); o["pump"] = []
    for lo, hi in ((13, 30), (31, 45)): b = (f2 >= lo) & (f2 <= hi); base = np.median(P2[:, b & (d > .4) & (d < 1.1)], 1)[:, None]; o["pump"].append(round(float(np.median((P2[:, b & (d < .15)] - base).sum(1) / P2[:, b].sum(1))), 3))
    sd = v[:, mid].std(1); m = np.median(sd); ok = (sd > .2 * m) & (sd < 5 * m); o["heart"], o["heart90"], o["rms"] = [], [], []
    e = v[:, np.round(r[(r > 300) & (r < v.shape[1] - 450)][:, None] + np.arange(150)).astype(int)]; l = np.median(e.std(2), 0); e = e[:, l < 3 * np.median(l)].mean(1); o["beat"] = float(np.median(e.std(1)[ok]))
    for lo, hi in B.values(): w = bp(y, lo, hi); e = comes_and_goes(w[ok], r - 1050); o["heart"].append(round(float(np.median(e)), 3)); o["heart90"].append(round(float(np.quantile(e, .9)), 3)); o["rms"].append(round(float(np.median(w[ok].std(1))), 2))
    o["rms"].append(round(float(np.median(bp(y, 31, 45)[ok].std(1))), 2)); w = x[:, :x.shape[1] // 500 * 500].reshape(30, -1, 500); o["over500"] = float((np.abs(w).max(2) > 500).any(0).mean()); f3, P3 = welch(y, fs=250, nperseg=1024); g = lambda lo, hi: P3[:, (f3 >= lo) & (f3 < hi)].mean(1); oc = [8, 9, 19]
    o["alpha"] = float(np.median(g(8, 12)[oc] / (.5 * (g(4, 7)[oc] + g(14, 20)[oc])))); o["high"] = float(np.median(P3[:, (f3 >= 45) & (f3 <= 70)].sum(1) / P3[:, (f3 >= 13) & (f3 < 30)].sum(1))); o["low_ch"], o["high_ch"] = float(sd.min() / m), float(sd.max() / m)
    return {a: (round(float(c), 3) if np.isscalar(c) else c) for a, c in o.items()}
def one(a):
    f, d = a; s = os.path.basename(f)[:-4]
    try:
        z = np.load(f); nd = z if d == "-" else np.load(f"{d}/{s}.npz"); lg = json.load(open(f"{os.path.dirname(f) if d == '-' else d}/log/{s}.json")); return dict(run=s, **quality(z["eeg"] * 1e6, nd["rpeaks"] * 250., lg["pump_hz"], len(z["trig"])))
    except Exception as e: return dict(run=s, error=repr(e))
if __name__ == "__main__":
    with Pool(int(sys.argv[2])) as p, open(sys.argv[1], "w") as o:
        for q in p.imap(one, [(f, sys.argv[3]) for f in sys.argv[4:]]): o.write(json.dumps(q) + "\n"); o.flush()
