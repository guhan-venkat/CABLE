"""pictures of the ECG: 8 s of signal with the saved beats, and the median beat, for some scans"""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from pathlib import Path; import detect as d
O = Path("/data/out/heartcheck/refute"); which = sys.argv[1]; names = sys.argv[2].split(","); fig, ax = plt.subplots(len(names), 3, figsize=(18, 2.1 * len(names)), gridspec_kw=dict(width_ratios=[3, 1, 1]))
for a, n in zip(ax, names):
    z = np.load(O / "ecg" / which / f"{n}.npz"); e, sf, t0, b = z["e"].astype(float), float(z["sf"]), float(z["t0"]), z["beats"]; s = int((t0 + 100) * sf); x = e[s:s + int(8 * sf)]; t = np.arange(len(x)) / sf + 100; a[0].plot(t, x - np.median(x), lw=.7); q = b[(b > 100) & (b < 108)]; a[0].vlines(q, *np.percentile(x - np.median(x), [0, 100]), color="r", lw=.8); a[0].set_title(n, fontsize=8, loc="left")
    y = d.fwd(e, 8, 20, sf); a[0].plot(t, y[s:s + len(x)], lw=.5, color="k")
    k = np.round((b[(b > 5) & (b < 250)] + t0) * sf).astype(int); E = np.stack([e[i - 75:i + 150] for i in k if i > 75 and i + 150 < len(e)]); a[1].plot(np.arange(-75, 150) / sf, np.median(E, 0)); a[1].plot(np.arange(-75, 150) / sf, np.percentile(E, [25, 75], 0).T, lw=.4, color="g")
    f = np.abs(np.fft.rfft(np.median(E, 0) - np.median(E))) ; a[2].plot(np.fft.rfftfreq(225, 1 / sf)[:40], f[:40])
plt.tight_layout(); plt.savefig(O / f"look_{which}.png", dpi=60)
