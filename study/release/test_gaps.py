"""gaps.py against the training code: gaps of 20 volumes at a site that the weights have never seen.
    python test_gaps.py WEIGHTS.npz REFERENCE.npz ARM EEG_DIR FEATURE_DIR HEART_DIR TR [number of scans]      REFERENCE: output of ../model/fill.py for the same member"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt
import cable, gaps
w, ref, arm, eeg, feat, hearts = sys.argv[1:7]; tr = float(sys.argv[7]); top = int(sys.argv[8]) if len(sys.argv) > 8 else 999; model = cable.load(w); P = np.load(ref); lp = butter(5, .15 / (.5 / tr), "low"); G = 20; R = []
z_ = lambda x: (x - x.mean(0)) / x.std(0); corr = lambda a, b: (z_(a) * z_(b)).mean(0)
for f in sorted(Path(eeg).glob("*.npz"))[:top]:
    s, n = f.stem.split("-scan"); q = np.load(Path(feat) / f"sub-{s[3:]}-run{int(n)}.npz"); raw, Y = q["Yraw"].astype(float), q["Ynb"].astype(float); z = np.load(f); beats = np.load(f"{hearts}/{f.stem}.npz")["t"]; al = np.arange(len(Y) - 12); mine = np.full((len(al), 7), np.nan); hit = []; t = time.time()
    want = P[[k for k in P.files if k.startswith(f"gap|{G}|{arm}|") and k.endswith(f.stem)][0]]; r = []
    for b in (0, 1):
        M = al[(al // G) % 2 == b]; y = raw.copy(); y[12 + M] = np.nan; full, sd = gaps.fill(model, z["eeg"], float(z["sfreq"]), tr, y, beats); hit.append((np.abs(raw[12 + M] - full[12 + M]) < 1.96 * sd[12 + M]).mean()); x = filtfilt(*lp, full, axis=0)[12:][M]; mine[M] = x; r.append([corr(x, Y[12:][M]).mean(), corr(want[M], Y[12:][M]).mean(), corr(x, want[M]).min()])
    R.append(np.r_[np.mean(r, 0)[:2], min(q[2] for q in r), np.mean(hit)]); print(f.stem, "r inside the gaps: gaps.py %.4f, training code %.4f, lowest agreement of a signal %.6f, hidden volumes inside the 95%% range %.3f" % tuple(R[-1]), f"{time.time() - t:.0f} s", flush=True)
print("mean", np.mean(R, 0).round(4), "lowest agreement", np.min([r[2] for r in R]).round(6))
