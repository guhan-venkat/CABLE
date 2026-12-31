"""Causal 26-channel log spectra (cf2) of the cleaned sleep EEG, for the alertness work. No fMRI is read.   python spec.py PROCS"""
import sys, re; from pathlib import Path
import numpy as np
def one(p):
    from sleep768 import vu26
    from scipy.signal import butter, sosfilt
    out = Path("/data/sleep/spec") / Path(p).name.replace("_run-", "-run")
    if out.exists(): return p.name
    e = np.load(p); x = vu26(e["eeg"].astype(np.float64) * 1e6, [str(c) for c in e["channels"]], float(e["sfreq"])); sf = float(e["sfreq"]); nb = int(x.shape[1] / sf / .8); ends = np.round((np.arange(nb) + 1) * .8 * sf).astype(int)
    xb = sosfilt(butter(4, [1, 45], btype="band", fs=sf, output="sos"), x, axis=1); L = int(2 * sf); han = np.hanning(L); f = np.fft.rfftfreq(L, 1 / sf); mk = [(f >= lo) & (f < lo + 2) for lo in range(1, 45, 2)]; F = np.full((nb, 26, 22), np.nan)
    for k, en in enumerate(ends):
        if en - L < 0 or en > x.shape[1] or (np.abs(x[:, max(0, en - int(.8 * sf)):en]) > 500).any(): continue
        P = np.abs(np.fft.rfft(xb[:, en - L:en] * han, axis=1)) ** 2; F[k] = np.log(np.stack([P[:, m].mean(1) for m in mk], 1) + 1e-30)
    out.parent.mkdir(exist_ok=True); np.savez_compressed(out, cf2=F.reshape(nb, -1).astype(np.float32)); return p.name
if __name__ == "__main__":
    import multiprocessing as mp
    root = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/data/sleep/eeg"); J = sorted(root.glob("*.npz"))
    with mp.get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for i, n in enumerate(pool.imap_unordered(one, J), 1): print(i, len(J), n, flush=True)
