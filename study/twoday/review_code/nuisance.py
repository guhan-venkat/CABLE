"""One line per volume for every used run: what in the EEG file could follow the body. Own code, EEG and motion only (no target).
 hf    log RMS of the first difference (movement and muscle), 61 channels      mus   log RMS 25-45 Hz, temporal channels     dl  log RMS 1-4 Hz      loud  log RMS 1-45 Hz
 eye   log RMS 1-8 Hz at Fp1 Fp2     ramp  R wave height of the ECG     hr  pulse rate      fd, 6 motion courses and their steps"""
import numpy as np, json, sys, os
from multiprocessing import Pool
from scipy.signal import butter, sosfiltfilt
U = json.load(open("/data/code2/jne/twoday/runs_used.json"))["runs"]; D = "/data/nat"
def one(r):
    z = np.load(f"{D}/eeg/{r}.npz"); f = np.load(f"{D}/fmri/{r}.npz"); x = z["eeg"].astype(np.float32) * 1e6; ch = [str(c) for c in z["channels"]]; V = len(f["fd"]); need = V * 525
    if x.shape[1] < need: x = np.pad(x, ((0, 0), (0, need - x.shape[1])), mode="edge")
    x = x[:, :need]; bp = lambda lo, hi: sosfiltfilt(butter(4, [lo, hi], "band", fs=250, output="sos"), x, axis=1); rms = lambda y, c=slice(None): np.log(np.sqrt((y[c].reshape(-1, V, 525) ** 2).mean(2)).mean(0) + 1e-3)
    ix = lambda L: [ch.index(c) for c in L]; o = dict(hf=rms(np.diff(x, axis=1, prepend=x[:, :1])), mus=rms(bp(25, 45), ix(["T7", "T8", "FT7", "FT8", "TP7", "TP8", "F7", "F8"])), dl=rms(bp(1, 4)), loud=rms(bp(1, 45)), eye=rms(bp(1, 8), ix(["Fp1", "Fp2"])))
    b = z["rpeaks"]; t = np.arange(V) * 2.1 + 1.05; e = z["ecg"].astype(float); k = np.round(b * 250).astype(int); ok = (k > 15) & (k < len(e) - 15); a = np.array([e[i - 12:i + 13].max() - np.median(e[i - 12:i + 13]) for i in k[ok]]); o["ramp"] = np.interp(t, b[ok], a / (np.median(np.abs(a)) + 1e-12)); o["hr"] = np.interp(t, (b[1:] + b[:-1]) / 2, 60 / np.diff(b)); o["fd"] = f["fd"]; m = f["motion"]; o["mot"] = np.c_[m, np.r_[np.zeros((1, 6)), np.diff(m, axis=0)]]
    return r, {k: np.asarray(v, np.float32) for k, v in o.items()}
if __name__ == "__main__":
    with Pool(int(sys.argv[1])) as p:
        o = {}
        for i, (r, d) in enumerate(p.imap_unordered(one, U, chunksize=2)): o.update({f"{k}|{r}": v for k, v in d.items()})
    np.savez("/data/rev/nuis.npz", **o); print("DONE", len(o))
