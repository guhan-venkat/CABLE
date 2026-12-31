"""Timing of the belt and the eye tracker against the EEG (no fMRI is read).
    python timing.py BODYDIR PHYSIO_DIR EEGDIR PROCS OUT.json
Eye: lag at which the tracker's losses of the pupil (blinks) match the slow frontal EEG best, searched over +-60 s around "first trigger of the tracker = first volume".
Belt: lag at which the belt matches the size of the R wave and the beat interval best (both move with breathing), searched over +-20 s."""
import sys, json, re
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
import body
B, D, E, procs, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
FS = 25.
def best(a, b, span):
    n = min(len(a), len(b)); a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean(); N = 2 ** int(np.ceil(np.log2(2 * n))); c = np.fft.irfft(np.fft.rfft(a, N) * np.conj(np.fft.rfft(b, N)), N); L = int(span * FS); lags = np.arange(-L, L + 1); c = c[lags % N] / (a.std() * b.std() * n + 1e-12); k = int(np.argmax(np.abs(c))); s = np.abs(c); s[max(0, k - 25):k + 26] = 0; return float(lags[k] / FS), float(c[k]), float(s.max())      # lag > 0: a comes later than b
def one(n):
    r = dict(run=n)
    try: return _one(n, r)
    except Exception as e: return dict(r, note=f"{type(e).__name__}: {e}"[:200])
def _one(n, r):
    f = E / f"{n}.npz"
    if not f.exists(): return dict(r, note="no EEG")
    z = np.load(f, allow_pickle=True); sf = float(z["sfreq"]); trig = np.asarray(z["trig"], float); rp = np.asarray(z["rpeaks"], float); sec = np.median(np.diff(np.sort(rp))) < 10; t0 = trig[0] if sec else trig[0] / sf; rp = np.sort(rp if sec else rp / sf) - t0; rp = rp[(rp > .1) & (rp < z["ecg"].shape[0] / sf - t0 - .1)]; key = "eeg" if "eeg" in z.files else "data"; ch = [str(c) for c in z["channels"]]
    X = z[key]; X = X if X.shape[0] == len(ch) else X.T; fr = X[[i for i, c in enumerate(ch) if c.upper() in ("FP1", "FP2")]].mean(0).astype(float); tt = np.arange(len(fr)) / sf - t0; g = np.arange(0, tt[-1], 1 / FS); q = np.load(Path(B) / f"{n}.npz", allow_pickle=True); s, d, k = re.match(r"nat(\d+)-scan(\d)-(.+)", n).groups(); k = re.sub(r"-(\d)$", r"_run-0\1", k); base = f"sub-{s}_ses-{int(d):02d}_task-{k}_recording-"
    r.update(eeg_trig=len(trig), belt_trig=len(q["trig"]) if "trig" in q.files else 0, eye_trig=len(q["eyetrig"]) if "eyetrig" in q.files else 0)
    if (D / f"{base}eyetracking_physio.tsv.gz").exists() and "eyetrig" in q.files:
        y = body.table(D / f"{base}eyetracking_physio.tsv.gz"); v = np.where(np.diff(np.r_[0, np.nan_to_num(y[:, 11])]) > 0)[0]; te = y[:, 0] - y[v[0], 0]; bl = (~(y[:, 3] > 0) | (y[:, 8] > 0)).astype(float); a = np.interp(g, te, bl, left=0, right=0); w = sosfiltfilt(butter(2, [1, 8], btype="band", fs=sf, output="sos"), fr); w = np.minimum(np.abs(w), np.percentile(np.abs(w), 99.5)); w = np.interp(g, tt, w); lag, c, second = best(w, a, 60); r.update(eye_lag=lag, eye_r=c, eye_second=second, start=json.loads((D / f"{base}eyetracking_physio.json").read_text()).get("StartTime"), time0=float(y[v[0], 0]))
    if (D / f"{base}respiratory_physio.tsv.gz").exists():
        y = body.table(D / f"{base}respiratory_physio.tsv.gz"); ok = np.isfinite(y[:, 1]); x = np.interp(g, y[ok, 0], y[ok, 1]); so = butter(3, [.1, .5], btype="band", fs=FS, output="sos"); x = sosfiltfilt(so, x); rr = np.diff(rp); m = (rr > .4) & (rr < 1.8); i = np.interp(g, rp[1:][m], rr[m]); i = sosfiltfilt(so, i); h = sosfiltfilt(butter(3, [5, 20], btype="band", fs=sf, output="sos"), z["ecg"].astype(float)); p = np.clip(np.round((rp + t0) * sf).astype(int), 0, len(h) - 1); w = int(.04 * sf); am = np.array([h[max(0, j - w):j + w + 1].max() for j in p]); am = np.minimum(am, np.percentile(am, 99)); am = sosfiltfilt(so, np.interp(g, rp, am))
        for nm, u in (("rr", i), ("amp", am)): lag, c, second = best(u, x, 20); r.update({f"belt_{nm}_lag": lag, f"belt_{nm}_r": c, f"belt_{nm}_second": second})
    return r
if __name__ == "__main__":
    import multiprocessing as mp
    N = [f.stem for f in sorted(Path(B).glob("*.npz"))]
    with mp.get_context("spawn").Pool(procs) as pool: O = list(pool.imap(one, N))
    json.dump(O, open(out, "w")); print("TIMING_DONE", len(O))
