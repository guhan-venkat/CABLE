"""The plain rule for comparison: occipital alpha power with its sign turned, convolved with a standard response.   python rule.py       writes /data/outside/rule.npz
O1, Oz, O2 against the average of the 61 channels, 8 to 11 Hz, power in 1 s windows every 0.1 s, log, times -1, two-gamma response, read at volumes 12 on. No training, no fMRI.  (`alpha12`: the same for 11 to 13 Hz, only to show where the flicker goes.)"""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
import scoring as S
def course(f, lo, hi):
    z = np.load(f); x = z["eeg"].astype(float) * 1e6; ch = [str(c) for c in z["channels"]]; x = x - x.mean(0); y = sosfiltfilt(butter(4, [lo, hi], "band", fs=250, output="sos"), x[[ch.index(c) for c in ("O1", "Oz", "O2")]], axis=1) ** 2
    c = np.concatenate([[0], np.cumsum(y.mean(0))]); t = np.arange(0, S.NV * S.TR, .1); a, b = [np.clip(np.round((t + d) * 250).astype(int), 0, y.shape[1]) for d in (-.5, .5)]; p = np.log((c[b] - c[a]) / np.maximum(b - a, 1) + 1e-9); p = -(p - p.mean())
    return S.zs(np.interp(S.V * S.TR, t, np.convolve(p, S.hrf(.1))[:len(t)]))
if __name__ == "__main__":
    F = {f.stem: f for f in sorted((S.OUT0 / "eeg").glob("nat*.npz")) if ".part" not in f.name} | {f.stem.replace("-checker", "-on"): f for f in sorted((S.NAT / "eeg").glob("nat*-checker.npz"))}
    np.savez(S.OUT0 / "rule.npz", **{f"alpha|{n}": course(f, 8, 11) for n, f in F.items()}, **{f"alpha12|{n}": course(f, 11, 13) for n, f in F.items()}); print("rule for", len(F), "recordings")
