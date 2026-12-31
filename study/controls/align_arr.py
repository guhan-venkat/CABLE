"""Copies of the network arrays (fair/gpu/une_prep.py) with aligned voltage in place of the EEG, for S11a: average reference, then whitening by the mean covariance of the recording's own past, updated every 8 s.
    python align_arr.py SRC DST KIND EPS PROCS       KIND one: one matrix for 1-45 Hz (nets.align)   bands: one for each of CABLE's seven bands (1-4, 4-8, 8-10, 10-13, 13-20, 20-30, 30-45 Hz), the whitened bands added up
EPS: share of the mean power that is added to the diagonal before the inverse root (CABLE .001). Channels leave with the usual size of scalp EEG (unit variance x 10 microvolts; bands: each band keeps its share of the power)."""
import os, sys; from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
from scipy.signal import butter, sosfilt
BANDS = [(1, 4), (4, 8), (8, 10), (10, 13), (13, 20), (20, 30), (30, 45)]
def whiten(b, x, eps, sf):
    """x whitened by the running mean covariance of b, both channels x time"""
    L, C, acc, out = 8 * sf, len(x), 0., np.empty_like(x); W = np.eye(C) / np.sqrt(np.trace(np.cov(b[:, :L])) / C)
    for n, s in enumerate(range(0, x.shape[1], L)):
        out[:, s:s + L] = W @ x[:, s:s + L]
        if s + L <= x.shape[1]: acc = acc + np.cov(b[:, s:s + L]); R = acc / (n + 1); w, V = np.linalg.eigh(R + eps * np.trace(R) / C * np.eye(C)); W = (V / np.sqrt(w)) @ V.T
    return out
def one(a):
    src, dst, kind, eps = a; z = dict(np.load(src)); x = z["eeg"].astype(np.float64); x = np.clip(x - x.mean(0), -500, 500); f = lambda lo, hi: sosfilt(butter(4 if kind == "one" else 3, [lo, hi], btype="band", fs=200, output="sos"), x, axis=1)
    if kind == "one": y = 10 * whiten(f(1, 45), x, eps, 200)
    else:
        B = [f(*b) for b in BANDS]; share = np.array([1., 1, 1, 1, 1, 1, 1]); y = 10 * sum(np.sqrt(s / share.sum()) * whiten(b, b, eps, 200) for b, s in zip(B, share))
    z["eeg"] = y.astype(np.float32); t = Path(dst).with_suffix(".tmp.npz"); np.savez(t, **z); os.replace(t, dst); return Path(dst).stem, round(float(y[:, 20000:].std()), 2)
if __name__ == "__main__":
    import multiprocessing as mp
    src, dst, kind, eps, n = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], float(sys.argv[4]), int(sys.argv[5]); dst.mkdir(parents=True, exist_ok=True); J = [(p, dst / p.name, kind, eps) for p in sorted(src.glob("*.npz")) if not (dst / p.name).exists()]
    with mp.get_context("spawn").Pool(n) as pool:
        for x in pool.imap_unordered(one, J): print(*x, flush=True)
    print("ALIGNED", kind, eps, len(J))
