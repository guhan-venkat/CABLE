"""UCL set, EEG only. Which heartbeat step did the authors run?  What it took away at beat k (signal before it minus their export) is written
as a weighted sum of the signal before it at the beats k-J .. k+J, aligned at the authors' own R marks. The weights show the template:
how many beats, whether only past ones, and whether the beat itself is in the average.
    python kernel.py ID [J] [T0 T1 ...]     T0 T1: window after the mark, seconds"""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np, ucl
from before import DIR
from scipy.signal import butter, sosfiltfilt
def load(i, lo=1., hi=12.):
    z = np.load(f"{DIR}/before/{i}.npz"); n, x, v, r = ucl.export(i); assert [str(c) for c in z["names"]] == n, (n, z["names"]); T = min(x.shape[1], z["x"].shape[1]); a = v[0]; b = min(a + 162000, T)
    sc = ucl.used(i); f = butter(4, [lo, hi], btype="band", fs=250, output="sos"); B, X = (sosfiltfilt(f, q[sc, :T], axis=1)[:, a:b] for q in (z["x"].astype(float), x))
    return [n[k] for k in sc], B, X, r[(r >= a) & (r < b)] - a
def weights(B, X, r, J, t0, t1, ridge=1e-3):
    w = np.arange(round(t0 * 250), round(t1 * 250)); k = np.arange(J, len(r) - J); k = k[(r[k - J] + w[0] >= 0) & (r[k + J] + w[-1] < B.shape[1])]; D = B - X; P = np.pad(B, ((0, 0), (500, 500))); S = np.stack([P[:, q + w + 500] for q in r]); M = 2 * J + 1; A = np.zeros((M, M)); c = np.zeros(M); yy = 0
    for q in k: Z = S[q - J:q + J + 1].reshape(M, -1); y = D[:, r[q] + w].ravel(); A += Z @ Z.T; c += Z @ y; yy += y @ y
    A[np.arange(M), np.arange(M)] += ridge * np.trace(A) / M; h = np.linalg.solve(A, c); return h, 1 - (yy - 2 * h @ c + h @ A @ h) / yy
if __name__ == "__main__":
    i = sys.argv[1]; J = int(sys.argv[2]) if len(sys.argv) > 2 else 30; W = [float(q) for q in sys.argv[3:]] or [.1, .5]; n, B, X, r = load(i); print(i, "channels", len(n), "beats", len(r), "median RR s", np.median(np.diff(r)) / 250, "| r(before, export) 1-12 Hz", round(float(np.median([np.corrcoef(a, b)[0, 1] for a, b in zip(B, X)])), 3))
    for t0, t1 in zip(W[::2], W[1::2]):
        h, ex = weights(B, X, r, J, t0, t1); print(f"window {t0} to {t1} s: explains {ex:.3f} of what was removed; sum of weights {h.sum():.3f}; weights x 1000 from beat -{J} to +{J}:"); print("  ", " ".join(f"{1000 * q:.0f}" for q in h))
