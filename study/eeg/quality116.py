"""Quality numbers of one cleaned ds000116 file (old or new cleaning, same rules for both).  EEG only.
   python quality116.py OUT.jsonl PROCS NEWDIR FILE...      NEWDIR: folder of the new files; their pump rates and, unless BEATS116 names a folder with other lists (r_s in s), their R times are used for every version
Same measures as quality768.py with the numbers of this scanner: TR 2.0 s, 32 slices, 34 electrodes.
 first, second, last   loudness (1-45 Hz) of the first, second and last volume over the median volume, median electrode
 locked                power at multiples of 0.5 Hz (1 / TR) over power half way between them, 2 to 45 Hz (1 = nothing locked to the volume; below 1 = taken out along with the template)
 slice                 the same at 16, 32 and 48 Hz
 pump                  share of 13-30 and 31-45 Hz power that sits in the cold-head lines
 beat                  loudness in uV of the average beat, 0 to 600 ms after the R wave, median electrode
 beat2                 uV rms of what is locked to the heart over one heart period, from odd x even beats (no noise floor; below zero = nothing left), all electrodes together
 heart, heart90        share of delta, theta, alpha, beta power that comes and goes with the heartbeat, median and 90% electrode
 rms                   delta, theta, alpha, beta, 31-45 Hz loudness in uV, median electrode, without the first and last two volumes
 over500               share of 2 s windows with a sample beyond 500 uV in any electrode;  alpha: 8-12 Hz over the mean of 4-7 and 14-20 Hz, O1 O2 Oz;  low_ch, high_ch: least and most loud electrode over the median one"""
import sys, os, json
import numpy as np
from multiprocessing import Pool
from scipy.signal import welch
from quality768 import comes_and_goes, bp, B
def beat2(y, r):
    P = int(np.median(np.diff(r))); a = -int(.3 * P); q = np.round(r).astype(int); q = q[(q + a >= 0) & (q + a + P <= y.shape[1])]; e = y[:, q[:, None] + a + np.arange(P)]; e = e - e.mean(2, keepdims=True); c = float((e[:, ::2].mean(1) * e[:, 1::2].mean(1)).mean()); return float(np.sign(c) * np.sqrt(abs(c)))
def quality(x, r, f0):
    """x: 34 x 85000 in uV, first sample = start of volume 0; r: R times in samples; f0: pump rate."""
    C, n = x.shape; nv = n // 500; x = x[:, :nv * 500].astype(float); v = bp(x, 1, 45); vol = np.sqrt((v.reshape(C, nv, 500) ** 2).mean(2)); rel = np.median(vol / np.median(vol, 1, keepdims=True), 0); mid = slice(1000, -1000); y = x[:, mid]; o = dict(first=rel[0], second=rel[1], last=rel[-1])
    f, P = welch(y, fs=250, nperseg=5000, noverlap=2500); h = np.arange(len(f)); near = lambda g, w: np.abs(g - np.round(g / f0) * f0) < w; k = np.arange(4, 90); k = k[~near(f[k * 10], .12) & ~near(f[k * 10 + 5], .12)]
    o["locked"] = float(np.median(np.mean(P[:, k * 10] / (.5 * (P[:, k * 10 + 5] + P[:, k * 10 - 5])), 1))); s = np.array([320, 640, 960]); o["slice"] = [round(float(np.median(P[:, j] / P[:, [j - 5, j + 5]].mean(1))), 2) for j in s]
    f2, P2 = welch(y, fs=250, nperseg=25000, noverlap=12500); d = np.abs(f2 - np.round(f2 / f0) * f0); o["pump"] = []
    for lo, hi in ((13, 30), (31, 45)): b = (f2 >= lo) & (f2 <= hi) & (np.abs(f2 - np.round(f2 / 12) * 12) > .5); base = np.median(P2[:, b & (d > .4) & (d < 1.1)], 1)[:, None]; o["pump"].append(round(float(np.median((P2[:, b & (d < .15)] - base).sum(1) / P2[:, b].sum(1))), 3))
    sd = v[:, mid].std(1); m = np.median(sd); ok = (sd > .2 * m) & (sd < 5 * m); o["heart"], o["heart90"], o["rms"] = [], [], []
    e = v[:, np.round(r[(r > 300) & (r < v.shape[1] - 450)][:, None] + np.arange(150)).astype(int)]; l = np.median(e.std(2), 0); e = e[:, l < 3 * np.median(l)].mean(1); o["beat"] = float(np.median(e.std(1)[ok])); o["beat2"] = beat2(bp(x, .8, 45, 2), r)
    for lo, hi in B.values(): w = bp(y, lo, hi); e = comes_and_goes(w[ok], r - 1000); o["heart"].append(round(float(np.median(e)), 3)); o["heart90"].append(round(float(np.quantile(e, .9)), 3)); o["rms"].append(round(float(np.median(w[ok].std(1))), 2))
    o["rms"].append(round(float(np.median(bp(y, 31, 45)[ok].std(1))), 2)); w = x.reshape(C, -1, 500); o["over500"] = float((np.abs(w).max(2) > 500).any(0).mean()); f3, P3 = welch(y, fs=250, nperseg=1024); g = lambda lo, hi: P3[:, (f3 >= lo) & (f3 < hi)].mean(1); oc = [31, 32, 33]
    o["alpha"] = float(np.median(g(8, 12)[oc] / (.5 * (g(4, 7)[oc] + g(14, 20)[oc])))); o["low_ch"], o["high_ch"] = float(sd.min() / m), float(sd.max() / m); return {a: (round(float(c), 3) if np.isscalar(c) else c) for a, c in o.items()}
def one(a):
    f, d = a; s = os.path.basename(f)[:-4]
    try: z = np.load(f); T = os.environ.get("BEATS116"); r = np.load(f"{T}/{s}.npz")["r_s"] if T else np.load(f"{d}/{s}.npz")["rpeaks"]; return dict(run=s, **quality(z["eeg"] * 1e6, r * 250., json.load(open(f"{d}/log/{s}.json"))["pump_hz"]))
    except Exception as e: return dict(run=s, error=repr(e))
if __name__ == "__main__":
    with Pool(int(sys.argv[2])) as p, open(sys.argv[1], "w") as o:
        for q in p.imap(one, [(f, sys.argv[3]) for f in sys.argv[4:]]): o.write(json.dumps(q) + "\n"); o.flush()
