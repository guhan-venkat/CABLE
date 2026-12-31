"""A start that does not begin from nothing: alignment and scaling take the training people's averages as a first guess with the weight of a few rows; the recording's own past takes over.
covs: cross-spectra (22 bins of 2 Hz) and covariances (7 bands) of every 0.8 s row, same windows and filters as experiments/bridge009/b9feat2.py; kept once per recording.
With all weights 0 the features equal those of b9feat2.py (fa_cf2, rc_cc7_2) and the scaling equals b9lib.causal_filter."""
import os
import numpy as np
from scipy.signal import butter, lfilter, sosfilt
C = 26; IU = np.triu_indices(C); SC = np.where(IU[0] == IU[1], 1., np.sqrt(2.)); B7 = [(1, 4), (4, 8), (8, 10), (10, 13), (13, 20), (20, 30), (30, 45)]; I = np.eye(C)
def full(u): u = np.asarray(u, float); M = np.zeros(u.shape[:-1] + (C, C)); M[..., IU[0], IU[1]] = u; M[..., IU[1], IU[0]] = u; return M
def covs(x, sf, nb, w=2., binw=2):
    xa = x - x.mean(0, keepdims=True); ends = np.round((np.arange(nb) + 1) * .8 * sf).astype(int); L = int(round(w * sf)); han = np.hanning(L); f = np.fft.rfftfreq(L, 1 / sf); masks = [(f >= lo) & (f < lo + binw) for lo in range(1, 45, binw)]
    xb = sosfilt(butter(4, [1, 45], btype="band", fs=sf, output="sos"), xa, axis=1); S = np.full((nb, len(masks), 351), np.nan, np.float32); K = np.full((nb, 7, 351), np.nan, np.float32); go = [k for k, e in enumerate(ends) if e - L >= 0 and e <= x.shape[1]]
    for k in go:
        Z = np.fft.rfft(xb[:, ends[k] - L:ends[k]] * han, axis=1)
        for b, m in enumerate(masks): S[k, b] = (np.real(Z[:, m] @ Z[:, m].conj().T) / m.sum())[IU]
    for b, (lo, hi) in enumerate(B7):
        y = sosfilt(butter(4, [lo, hi], btype="band", fs=sf, output="sos"), xa, axis=1)
        for k in go: cv = np.cov(y[:, ends[k] - L:ends[k]]); K[k, b] = (cv / np.trace(cv) + 1e-6 * I)[IU]
    return S, K
def shape(S, K):
    """a recording's average spatial shape: every bin's mean cross-spectrum with mean diagonal 1, every band's mean covariance"""
    s = full(np.nanmean(S.astype(np.float64), 0)); return s / (np.trace(s, axis1=1, axis2=2)[:, None, None] / C), full(np.nanmean(K.astype(np.float64), 0))
def white(R, floor=None): w, V = np.linalg.eigh(R); return np.einsum("bij,bj,bkj->bik", V, 1 / np.sqrt(np.maximum(w, 1e-9) if floor else w), V)
def aligned(S, K, prior=None, n0=0., step=10, shrink=1e-3, own=None):
    """fa_cf2 (rows x 572), rc_cc7_2 (rows x 2457). prior: (shape of the spectra, of the covariances) with the weight of n0 rows. own: (sum of S, sum of K, rows) of earlier EEG of the same person"""
    nb, nf = S.shape[:2]; ok = np.isfinite(S[:, 0, 0]); A = np.full((nb, C, nf), np.nan); T = np.full((nb, 351, 7), np.nan); tr = lambda M: np.trace(M, axis1=1, axis2=2)[:, None, None] / C
    a, k_, n = (np.zeros((nf, C, C)), np.zeros((7, C, C)), 0) if own is None else (own[0].copy(), own[1].copy(), own[2]); W = Wk = None
    for k in range(nb):
        if (k % step == 0 and n > 0) or k == 0:
            if n > 0: R = (n0 * tr(a / n) * prior[0] + a) / (n0 + n) if n0 else a / n; Q = (n0 * prior[1] + k_) / (n0 + n) if n0 else k_ / n
            elif n0: R, Q = prior
            else: R = Q = None
            W = None if R is None else white(R + shrink * tr(R) * I); Wk = np.repeat(I[None] * np.sqrt(C), 7, 0) if Q is None else white(Q, True)
        if not ok[k]: continue
        s = full(S[k]); q = full(K[k]); t = tr(s)[:, 0]
        if W is None: A[k] = np.log(np.maximum(np.diagonal(s, axis1=1, axis2=2) / t, 1e-30)).T
        else: A[k] = np.log(np.maximum(np.einsum("bij,bjk,bik->bi", W, s, W) / (t if n == 0 else 1.), 1e-30)).T
        w, V = np.linalg.eigh(Wk @ q @ Wk); T[k] = (np.einsum("bij,bj,bkj->bik", V, np.log(np.clip(w, 1e-9, None)), V)[:, IU[0], IU[1]] * SC).T
        a += s; k_ += q; n += 1
    return A.reshape(nb, -1), T.reshape(nb, -1)
def running(x, m0=0., v0=1., a=0., b=0.):
    """distance from the running mean in running SDs; the mean starts from m0 with the weight of a rows, the variance from v0 with the weight of b rows (a = b = 0: b9lib.causal_zs)"""
    n = np.arange(1, len(x) + 1)[:, None]; s1 = np.cumsum(x, 0); s2 = np.cumsum(x ** 2, 0); own = s1 / n; m = (a * m0 + s1) / (a + n) if a else own; v = np.maximum(s2 / n - own ** 2, 0); s = np.sqrt((b * v0 + n * v) / (b + n)); o = np.zeros_like(x)
    if b: o = (x - m) / (s + 1e-9)
    else: s[:2] = 1.; o = (x - m) / (s + 1e-9)
    if not a: o[:2] = 0
    return o
def fill(x, valid, first):
    x = np.where(valid[:, None], x, np.nan); m = np.isfinite(x); i = np.where(m, np.arange(len(x))[:, None], 0); np.maximum.accumulate(i, axis=0, out=i); o = np.take_along_axis(x, i, 0); f = np.argmax(m, 0); lead = np.arange(len(x))[:, None] < f[None]; return np.where(lead, first, o)
HP = butter(2, .002 * 2 * .8, btype="high")
def scaled(X, valid, stat=None, a=0., b=0., b2=None):
    """standardized, high-pass at 0.002 Hz, standardized again. stat: (mean, variance, variance after the filter) of the training people"""
    if stat is None: return running(lfilter(*HP, running(fill(X, valid, 0.)), axis=0))
    m0, v0, v1 = stat; return running(lfilter(*HP, running(fill(X, valid, m0), m0, v0, a, b), axis=0), 0., v1, a, b if b2 is None else b2)
