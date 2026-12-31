"""The start of a recording. Without this file the running scaling of a recording starts from nothing: its first minutes are compared with a mean and an SD of a few rows.
With START="a,b" it starts from the training people: their average level of every feature counts as a rows (0.8 s each) and their average variance as b rows, and the recording's own past takes over.
a = b = 0 gives b9lib.featurize."""
import numpy as np
from scipy.signal import butter, lfilter
HP = butter(2, .002 * 2 * .8, btype="high")                                  # as K["hp"] in b9rev2.py
def raw(r, cfg):
    """features of one recording before any scaling (float32), and the size of every block"""
    return np.concatenate([r[f] for f in cfg["fams"]], 1).astype(np.float32), [r[f].shape[1] for f in cfg["fams"]]
def running(x, m0, v0, a, b):
    n = np.arange(1, len(x) + 1)[:, None]; s = np.cumsum(x, 0); own = s / n; v = np.maximum(np.cumsum(x ** 2, 0) / n - own ** 2, 0); return (x - (a * m0 + s) / (a + n)) / (np.sqrt((b * v0 + n * v) / (b + n)) + 1e-9)
def fill(x, ok, first):
    """a row without valid features keeps the last ones; before the first valid row: the average of the training people"""
    x = np.where(ok[:, None], x, np.nan).astype(np.float64); m = np.isfinite(x); i = np.where(m, np.arange(len(x))[:, None], 0); np.maximum.accumulate(i, axis=0, out=i); o = np.take_along_axis(x, i, 0); f = np.argmax(m, 0); f[~m.any(0)] = len(x); return np.where(np.arange(len(x))[:, None] < f[None], first, o)
def scale(R, sizes, ok, tr, use, a, b):
    """R: raw features of all recordings; ok: valid rows. Averages from the recordings tr; returns {i: scaled features} for the recordings `use`"""
    q = lambda i: R[i][ok[i]].astype(np.float64); m0 = np.nanmean([np.nanmean(q(i), 0) for i in tr], 0); v0 = np.nanmean([np.nanvar(q(i), 0) for i in tr], 0); Z = {i: lfilter(*HP, running(fill(R[i], ok[i], m0), m0, v0, a, b), axis=0) for i in use}; v1 = np.mean([Z[i].var(0) for i in tr], 0)
    w = np.concatenate([np.full(k, np.sqrt(sizes[0] / k)) for k in sizes]); return {i: (running(z, 0., v1, a, b) * w).astype(np.float32) for i, z in Z.items()}
