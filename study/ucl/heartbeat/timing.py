"""Person 32: is the export's first volume mark on the scanner noise, and is the cut found from the time stamps right?  EEG only.
Raw file: onset of the noise (jump of the sample-to-sample difference, all channels) near the mark; match of every volume with the mean one.
Export against rebuilt signal: lag of the best match, over the whole scan and in its first and last third.
    python timing.py 32,35"""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import glob, numpy as np, ucl; from before import DIR, shift; from scipy.signal import butter, sosfiltfilt
for i in sys.argv[1].split(","):
    o = shift(i); n, x, v, r = ucl.export(i); f = glob.glob(f"{ucl.SRC}/EEG*/{i}/raw/*.eeg")[0]; X = np.memmap(f, "<i2", "r").reshape(-1, 64); m = (v + o) * 20; sc = [k for k, c in enumerate(n) if c != "ECG"]; L = 10800
    d = np.median(np.abs(np.diff(X[m[0] - 5000:m[0] + 5000][:, sc].astype(float) * .5, axis=0)), 1); q = np.percentile(d[:4000], 99); on = np.flatnonzero(d > 5 * q); g = [k for k in on if k > 4000]
    e = np.median(np.abs(np.diff(X[m[-1] + L - 5000:min(len(X), m[-1] + L + 5000)][:, sc].astype(float) * .5, axis=0)), 1); en = np.flatnonzero(e > 5 * q)
    ref = sc[int(np.argmax(np.abs(np.diff(X[m[100]:m[101]][:, sc].astype(float), axis=0)).mean(0)))]; y = X[:, ref] * .5; T = np.mean([y[k:k + L] - y[k:k + L].mean() for k in m[100:200]], 0); c = [np.corrcoef(y[k:k + L], T)[0, 1] if k + L <= len(y) else np.nan for k in np.r_[m[0] - L, m, m[-1] + L]]
    z = np.load(f"{DIR}/before/{i}.npz")["x"]; h = butter(4, [6, 13], btype="band", fs=250, output="sos"); a, b = v[0], min(v[0] + 162000, x.shape[1]); A, B = sosfiltfilt(h, x[sc][:, a:b], axis=1), sosfiltfilt(h, z[sc][:, a:b].astype(float), axis=1)
    def lag(s): return max(((np.median([np.corrcoef(p[s][60:-60], np.roll(w, l)[s][60:-60])[0, 1] for p, w in zip(A[::4], B[::4])]), l) for l in range(-50, 51)))
    show = lambda q: (round(float(q[0]), 3), int(q[1])); k = A.shape[1] // 3; print(i, "cut at sample", o, "| first noise after the mark, ms", None if not g else round((on[on > 4000][0] - 5000) / 5, 1), "| last noise after last volume's end, ms", round((en[-1] - 5000) / 5, 1) if len(en) else None, "| match with the mean volume: before the first", round(c[0], 3), "first", round(c[1], 3), "lowest inside", round(np.nanmin(c[1:-1]), 3), "last", round(c[-2], 3), "after the last", round(c[-1], 3), "| best lag (r, samples of 4 ms): all", show(lag(slice(None))), "first third", show(lag(slice(0, k))), "last third", show(lag(slice(2 * k, 3 * k))), flush=True)
