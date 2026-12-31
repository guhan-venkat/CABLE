"""look at a scan in which my beat finder doubled the rate: shape of the two halves of the beats"""
import sys, numpy as np
import hc_beats as b, hc_core as c
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks
for a in sys.argv[1:]:
    d, r = a.split("/")
    if d == "nb": y, fs, mark = b.nb_ecg(r)
    else: z = np.load({"rest": "/data/eeg2b/rest/sub-{}_run-{}.npz", "ucl": str(c.EV / "ucl/eeg/sub-{}_run-{}.npz")}[d].format(r[3:5], int(r[-2:]))); y, fs, mark = z["ecg"], float(z["sfreq"]), z["rpeaks"]
    x = y.astype(float); x = (x - np.median(x)) / np.median(np.abs(x - np.median(x)))
    f = sosfiltfilt(butter(3, [5, 30], "band", fs=fs, output="sos"), x)
    e = np.sqrt(uniform_filter1d(f * f, int(.08 * fs))); top = uniform_filter1d(maximum_filter1d(np.minimum(e, 4 * np.median(maximum_filter1d(e, int(2 * fs)))), int(1.6 * fs)), int(10 * fs))
    pk, _ = find_peaks(e / top, height=.45, distance=int(.42 * fs)); pk, s, tpl, a0 = b.align(f, pk, fs, .25, .42); k = b.chain(s, pk - a0, fs); dd = np.diff(k) / fs
    print(a, "beats", len(k), "median interval", np.median(dd), "halves", np.median(dd[::2]), np.median(dd[1::2]), "saved", len(mark))
    H = [k[i::2] + a0 for i in (0, 1)]; T = [b.template(f, h, fs)[0] for h in H]
    print("  like", np.corrcoef(*T)[0, 1], "size", [round(float(np.abs(t).max()), 2) for t in T], "steep", [round(float(np.abs(np.diff(t)).max()), 3) for t in T], "quality", np.median(s[k]))
    m = mark[(mark > 1) & (mark < len(y) / fs - 1.5)]; q = (m * fs).astype(int); w = np.median(np.stack([f[i - int(.3 * fs):i + int(1.0 * fs)] for i in q]), 0); print("  mean band-passed ECG around the saved marks, every 40 ms from -0.3 s:", np.round(w[::10], 1))
