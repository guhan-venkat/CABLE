"""Released cleaned EEG of NATVIEW against ours, same runs, same volumes. EEG only.   python released.py PROCS REGEX OUT.csv
The released files had pieces cut out. Whole volumes that are still in one piece are found through the R128 markers that survived (their latency in the cut file, their
number in the raw file). On these volumes, for both versions (average reference, the channels both have, 1-45 Hz):
 lag, r      shift in ms at which the two agree best (median channel) and r there: tests the time zero
 kept        share of the volumes that the released file still has in one piece;   chans: channels it still has;   ics: independent components removed
 vol         mean over volumes: its power times the number of volumes over the power of one volume (1 = nothing locked to the scanner), median channel
 slice18/36  power within .25 Hz of the slice rate over the power 0.6 to 2 Hz next to it, median channel
 beat        the same as vol for heartbeats (window R - 0.1 to R + 0.6 s), median channel, for 1-13 Hz"""
import csv, json, os, re, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import runs as N
from scipy.signal import butter, sosfiltfilt
bp = lambda x, lo, hi: sosfiltfilt(butter(4, [lo, hi], "band", fs=250, output="sos"), x, axis=-1)
def one(r):
    import scipy.io as sio
    f = N.path(r, "eeg").replace("/raw_data/", "/preproc_data/") + ".set"; g = f"/data/nat/eeg/{r['run']}.npz"
    if not (os.path.exists(f) and os.path.exists(g)): return None
    try:
        m = sio.loadmat(f, squeeze_me=True, struct_as_record=False); z = np.load(g); lab = [str(c.labels) for c in np.atleast_1d(m["chanlocs"])]; X = np.asarray(m["data"], float); ev = np.atleast_1d(m["event"]); lat = np.array([float(e.latency) - 1 for e in ev]); typ = [str(e.type).strip() for e in ev]
        raw = [l.split(",") for l in open(N.path(r, "eeg") + ".vmrk", encoding="utf-8", errors="replace") if re.match(r"Mk\d+=", l)]; num = {int(l[0].split("=")[0][2:]): (l[1].strip(), int(l[2]) - 1) for l in raw}; k0 = [v[1] for v in num.values() if v[0] == "R128"]; at = {p: k for k, p in enumerate(k0)}
        bnd = np.sort(lat[[t == "boundary" for t in typ]]); V = []
        for e, t, l in zip(ev, typ, lat):
            q = int(e.bvmknum) if t == "R128" and np.size(e.bvmknum) else -1
            if q in num and num[q][0] == "R128": s = l; k = at[num[q][1]]; j = np.searchsorted(bnd, s + 1e-6); ok = j >= len(bnd) or bnd[j] > s + 525; V += [(k, s)] if ok and round(s) + 525 <= X.shape[1] else []
        ch = [c for c in lab if c in list(z["channels"])]; A = bp(X[[lab.index(c) for c in ch]], 1, 45); B = z["eeg"].astype(float)[[list(z["channels"]).index(c) for c in ch]] * 1e6; B = bp(B - B.mean(0), 1, 45); A = A - A.mean(0); nv = B.shape[1] // 525; V = [(k, s) for k, s in V if 2 <= k < nv - 2]
        a = np.stack([A[:, round(s):round(s) + 525] for k, s in V], 1); L = np.arange(-25, 26); C = []
        for l in L: b = np.stack([B[:, k * 525 + l:k * 525 + l + 525] for k, s in V], 1); C.append(np.median([np.corrcoef(u.ravel(), v.ravel())[0, 1] for u, v in zip(a, b)]))
        b = np.stack([B[:, k * 525:k * 525 + 525] for k, s in V], 1); lock = lambda x: float(np.median(len(V) * (x.mean(1) ** 2).mean(1) / (x ** 2).mean((1, 2)))); fr = np.fft.rfftfreq(2100, 1 / 250)
        def line(x, f0):                                                                                                # four volumes in a row give 0.12 Hz bins
            o = []
            for i in range(len(V) - 3):
                if V[i + 3][0] == V[i][0] + 3 and abs(V[i + 3][1] - V[i][1] - 1575) < 2: P = np.abs(np.fft.rfft(np.concatenate([x[:, i + j] for j in range(4)], 1) * np.hanning(2100), axis=1)) ** 2; o.append(np.c_[P[:, np.abs(fr - f0) < .25].mean(1), P[:, (np.abs(fr - f0) > .6) & (np.abs(fr - f0) < 2)].mean(1)])
            o = np.mean(o, 0) if o else np.full((len(x), 2), np.nan); return float(np.median(o[:, 0] / o[:, 1]))
        R = z["rpeaks"] * 250; pos = {k: s for k, s in V}; w = np.arange(-25, 150); a13, b13 = bp(A, 1, 13), bp(B, 1, 13); ea, eb = [], []
        for t in R:
            k = int(t // 525); q = int(round(t - 525 * k))
            if k in pos and k + 1 in pos and k - 1 in pos and abs(pos[k + 1] - pos[k] - 525) < 2 and abs(pos[k] - pos[k - 1] - 525) < 2: ea.append(a13[:, round(pos[k]) + q + w]); eb.append(b13[:, 525 * k + q + w])
        be = lambda e: float(np.median(len(e) * (np.mean(e, 0) - np.mean(e, 0).mean(1, keepdims=True)).__pow__(2).mean(1) / np.mean([(v - v.mean(1, keepdims=True)) ** 2 for v in e], 0).mean(1))) if len(e) > 20 else np.nan
        return dict(run=r["run"], lag_ms=int(L[int(np.argmax(C))] * 4), r=round(max(C), 3), kept=round(len(V) / (nv - 4), 3), chans=len(lab), ics=X.shape[0] - np.shape(m["icaweights"])[0] if np.ndim(m["icaweights"]) == 2 else "", vol_released=round(lock(a), 1), vol_ours=round(lock(b), 1), slice18_released=round(line(a, 38 / 2.1), 2), slice18_ours=round(line(b, 38 / 2.1), 2), slice36_released=round(line(a, 76 / 2.1), 2), slice36_ours=round(line(b, 76 / 2.1), 2), beats=len(ea), beat_released=round(be(ea), 1), beat_ours=round(be(eb), 1), rms_released=round(float(np.median(a.std((1, 2)))), 1), rms_ours=round(float(np.median(b.std((1, 2)))), 1))
    except Exception as e: import traceback; return dict(run=r["run"], error=repr(e)[:200] + traceback.format_exc()[-300:])
if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(int(sys.argv[1])) as p: O = [o for o in p.map(one, [r for r in N.runs() if re.search(sys.argv[2], r["run"])], chunksize=1) if o]
    K = [k for k in max(O, key=len)]; w = csv.DictWriter(open(sys.argv[3], "w"), K + ["error"], restval=""); w.writeheader(); w.writerows(O); [print(o) for o in O]
