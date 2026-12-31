"""Strictly forward heartbeat tracking for ECG recorded inside the scanner. At the end of every 0.8 s bin it gives the beats as they were known AT THAT MOMENT.

1. forward band-pass .8 to 20 Hz (Butterworth, runs forward only), every second sample; spikes clipped at 8 x the median size of the last 20 s
2. template (150 ms before to 200 ms after the beat) = median of the beats found in the last 60 s; read again every 5 s from the past only. Start: the first 20 s of the file.
3. correlation of the template with the signal; the value for moment r needs the signal up to r + .2 s
4. forward chain: every beat adds its correlation, every interval costs 6 log(interval / usual interval)^2, usual = median of the last 25 intervals. At the end of a bin the best chain that ends
   before (end of bin - .2 s) in a beat with at least 60% of the usual correlation is traced back. Nothing later than the end of the bin is touched (tested in causal_test).
chains(e, sf, t0, n) -> beats (n bins x 24, seconds after the first trigger, nan where missing)"""
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, find_peaks
PRE, POST, AL = .15, .2, 6.
def fwd(x, lo, hi, sf, n=2): s = butter(n, [lo, hi], btype="band", fs=sf, output="sos"); return sosfilt(s, x, zi=sosfilt_zi(s) * x[0])[0]
def ncc(y, M, a, b):
    """correlation of the template M with y[r - pre .. r + post] for r in [a, b)"""
    p, L = int(PRE * 125), len(M); W = np.lib.stride_tricks.sliding_window_view(y[a - p:b - p + L - 1], L); W = W - W.mean(1, keepdims=True); m = M - M.mean(); return W @ m / np.sqrt((W ** 2).sum(1) * (m ** 2).sum() + 1e-9)
def period(v):
    m = 4 * np.median(np.abs(v)) + 1e-9; v = np.clip(v, -m, m); v = v - v.mean(); n = len(v); f = np.fft.rfft(v, 2 * n); r = np.fft.irfft(np.abs(f) ** 2)[:240]; r = r / r[0] / (1 - np.arange(240) / n); p, _ = find_peaks(r[55:220])
    if not len(p): return 105.
    q = p + 55; h = r[q]; t = q[h.argmax()]; half = [c for c in q if abs(c - t / 2) < .06 * t and r[c] > .7 * h.max()]; return float(half[0] if half else t)
def chain(c, T, S=None, B=None, a=0):
    """forward recursion over the peaks of c; returns peaks, score, predecessor"""
    p, _ = find_peaks(c, height=.05); S = c[p].copy(); B = np.full(len(p), -1)
    for j in range(len(p)):
        i = np.arange(np.searchsorted(p, p[j] - 2.3 * T), np.searchsorted(p, p[j] - .45 * T))
        if len(i): v = S[i] - AL * np.log((p[j] - p[i]) / T) ** 2; k = v.argmax(); S[j] = c[p[j]] + max(v[k], 0); B[j] = i[k] if v[k] > 0 else -1
    return p, S, B
def trace(p, S, B, T, end, h=None, need=0.):
    q = np.flatnonzero((p <= end) & (p > end - 1.6 * T) & ((h[p] >= need) if h is not None else True))
    if not len(q): q = np.flatnonzero(p <= end)[-1:]
    if not len(q): return np.zeros(0, int)
    e = q[S[q].argmax()]; o = []
    while e >= 0: o.append(p[e]); e = B[e]
    return np.array(o[::-1])
def batch(y, T0=None):
    """template and usual interval from one stretch that lies wholly in the past"""
    P, Q = int(PRE * 125), int(POST * 125) + 1; n = len(y); T1 = period(y); best = None
    for T in (T1, 2 * T1, T1 / 2):
        if not 58 <= T <= 215: continue
        for sg in (1, -1):
            z = sg * y; p, _ = find_peaks(z, distance=int(.6 * T)); p = p[(p > P) & (p < n - Q)]
            if len(p) < 5: continue
            for k in range(5):
                E = np.stack([y[i - P:i + Q] for i in p]); M = np.median(E, 0)
                if k: r = np.array([np.corrcoef(v, M)[0, 1] for v in E]); M = np.median(E[r >= np.median(r)], 0)
                c = np.zeros(n); c[P:n - Q] = ncc(y, M, P, n - Q); g = chain(c, T); p2 = trace(*g, T, n); p2 = p2[(p2 > P) & (p2 < n - Q)]
                if len(p2) < 5: break
                p = p2
            Pl, Ql = int(.3 * 125), int(.5 * 125); u = p[(p > Pl) & (p < n - Ql)]                                          # two different waves of one beat taken for two beats: every second one looks different on a longer stretch
            if len(u) >= 10:
                L2 = np.stack([y[i - Pl:i + Ql] for i in u]); e1, e2 = np.median(L2[::2], 0), np.median(L2[1::2], 0)
                if np.corrcoef(e1, e2)[0, 1] < .8: continue
            s = c[p].mean(); pk, _ = find_peaks(c, height=.8 * np.median(c[p])); left = np.mean([np.min(np.abs(p - j)) > .3 * T for j in pk]) if len(pk) else 0; s -= max(0, left - .03)
            if best is None or s > best[0] + .02: best = (s, M, float(np.median(np.diff(p))), p)
    return best
def chains(e, sf, t0, n, tr_bin=.8, boot=20., keep=24):
    step = int(round(sf / 125)); y = fwd(np.asarray(e, float), .8, 20., sf)[::step]; f = 125.; N = len(y); P, Q = int(PRE * f), int(POST * f) + 1
    sz = np.array([np.median(np.abs(y[max(0, i - 2500):i + 1])) if i > 250 else np.median(np.abs(y[:251])) for i in range(0, N, 125)]).repeat(125)[:N]; sz = np.r_[sz, np.full(N - len(sz), sz[-1])]; y = np.clip(y, -8 * 1.48 * sz, 8 * 1.48 * sz)
    b0 = max(int(boot * f), int(t0 * f) if t0 >= boot else 0); s0 = max(0, b0 - int(40 * f)); best = batch(y[s0:b0]); M, T = (best[1], best[2]) if best else (y[:P + Q], 105.)
    c = np.zeros(N); lo = max(P, s0); hi = b0 - Q; c[lo:hi] = ncc(y, M, lo, hi); done = hi; X = np.full((n, keep), np.nan); ends = ((t0 + (np.arange(n) + 1) * tr_bin) * f).astype(int); nextup, recheck = b0 + 5 * f, b0 + 20 * f; w0 = lo
    for k in range(n):
        b = min(ends[k], N)
        if b <= b0: continue
        if b - Q > done: c[done:b - Q] = ncc(y, M, done, b - Q); done = b - Q
        a = max(w0, done - int(45 * f)); g = chain(c[a:done], T); p = trace(*g, T, done - a - 3) + a                    # 45 s of the past are enough for the best chain
        if not len(p): continue
        cs = float(np.median(c[p[-30:]])); p = trace(*g, T, done - a - 3, c[a:done], .6 * cs) + a
        if not len(p): continue
        q = p[-keep:]; X[k, -len(q):] = q / f - t0
        if b >= nextup:                                                                                                  # new template, new usual interval, from the past only
            i = p[(p > P) & (p < b - Q)]; E = np.stack([y[j - P:j + Q] for j in i]) if len(i) > 8 else None; nextup = b + 5 * f
            if E is not None: r = np.array([np.corrcoef(v, M)[0, 1] for v in E]); M2 = np.median(E[r >= np.median(r)], 0); M = .5 * M + .5 * M2 * (np.ptp(M) / (np.ptp(M2) + 1e-9)); T = float(np.clip(np.median(np.diff(p[-26:])), 55, 220))
            if b >= recheck:
                recheck = b + 20 * f; q = y[max(0, b - int(40 * f)):b]; z = batch(q)
                if z is not None and (abs(np.log(z[2] / T)) > .35 or z[0] > c[i].mean() + .1) and z[0] > c[i].mean() + .02: M, T = z[1], z[2]; a2 = max(P, b - int(45 * f)); c[a2:done] = ncc(y, M, a2, done); w0 = max(w0, a2)
    return X
def two(X, dead=.2, tr_bin=.8):
    """the two numbers of heart.py from the beats as known at the end of every bin"""
    n = len(X); x = np.full((n, 4), np.nan)
    for k in range(n):
        t = X[k][np.isfinite(X[k])]
        if len(t) < 5: continue
        b = (k + 1) * tr_bin; rr = np.diff(t); ok = (rr > .4) & (rr < 1.8); T, rr = t[1:][ok] + dead, rr[ok]; q = (T > b - 12) & (T <= b)
        if q.sum() >= 4: x[k] = 60 / rr[q][-4:].mean(), np.log(rr[q].std() + .005), 0, 0
    g = np.isfinite(x[:, 0]); return x[np.maximum.accumulate(np.where(g, np.arange(n), np.argmax(g)))] if g.any() else x
def causal_test(e, sf, t0, n, at):
    """cut the file at the end of bin `at`, replace the rest by noise: the beats known at every bin up to `at` must be the same to the last digit"""
    A = chains(e, sf, t0, n); m = int(np.ceil((t0 + (at + 1) * .8) * sf)) + 2; e2 = np.asarray(e, float).copy(); e2[m:] = np.random.default_rng(0).normal(0, 5 * np.std(e), len(e) - m); B = chains(e2, sf, t0, n); return bool(np.array_equal(A[:at + 1], B[:at + 1], equal_nan=True)), bool(np.array_equal(A, B, equal_nan=True))
