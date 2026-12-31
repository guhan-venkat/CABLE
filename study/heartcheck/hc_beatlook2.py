import sys, numpy as np
import hc_beats as b, hc_core as c
from scipy.signal import butter, sosfiltfilt, welch
for r in sys.argv[1:]:
    y, fs, mark = b.nb_ecg(r); t = np.load(f"/data/out/heartcheck/beats/nb/{r}.npz")["t"]; sv = np.load(c.EV / f"heart/nb/{r}.npz")["t"]
    x = y.astype(float); x = (x - np.median(x)) / np.median(np.abs(x - np.median(x))); f = sosfiltfilt(butter(3, [5, 30], "band", fs=fs, output="sos"), x)
    for nm, a in (("mine", t), ("saved", sv)):
        off = np.concatenate([a[(a >= m - .1) & (a < m + .9)] - m for m in mark if 1 < m < 1200]); h = np.histogram(off, np.arange(-.1, .91, .05))[0]; print(r, nm, "per mark, offsets from -0.1 s in steps of 50 ms:", np.round(h / len(mark), 2))
    for nm, a in (("mine", t), ("saved", sv), ("marks", mark)): d = np.diff(a); print("   ", nm, len(a), "intervals 5,25,50,75,95%:", np.round(np.percentile(d, [5, 25, 50, 75, 95]), 3), "share outside 0.4-1.8:", round(float(((d < .4) | (d > 1.8)).mean()), 3))
    p, q = welch(f, fs, nperseg=int(4 * fs)); print("    strongest lines (Hz):", p[np.argsort(-q)[:8]])
    for u in (100, 600, 1000):
        i = int(u * fs); print(f"    {u}-{u+3} s, |band-passed| max in 100 ms:", np.round(np.abs(f[i:i + int(3 * fs)]).reshape(-1, int(.1 * fs)).max(1), 1), "marks", np.round(mark[(mark > u) & (mark < u + 3)] - u, 2), "mine", np.round(t[(t > u) & (t < u + 3)] - u, 2), "saved", np.round(sv[(sv > u) & (sv < u + 3)] - u, 2))
