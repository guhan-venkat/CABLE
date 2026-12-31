"""Heartbeat detectors written for this check. No fMRI is read here; settings were chosen on the ECG alone.

online_pt   strictly forward. Pan and Tompkins 1985 in short form: forward band-pass 8-20 Hz, derivative, square, mean over the last 100 ms; a peak is accepted when it stands
            above noise level + .3 (beat level - noise level), both levels medians of the last 8 peaks of their kind, and .3 s after the last beat. No search back.
online_tm   strictly forward. Correlation of the last 200 ms of the forward-filtered ECG with a template that is the running mean of the accepted beats of the past; started by online_pt.
two_ma      second, independent detector (Elgendi 2010/2013): band-pass 8-20 Hz, square, 120 ms mean against 600 ms mean, blocks wider than 80 ms. Uses the whole recording (centred windows).
Every function returns the R times in seconds from the start of the array and the moment at which each beat was known (online ones)."""
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt, find_peaks
def fwd(x, lo, hi, sf, n=2): s = butter(n, [lo, hi], btype="band", fs=sf, output="sos"); return sosfilt(s, x, zi=sosfilt_zi(s) * x[0])[0]
def trail(x, w): c = np.cumsum(np.r_[0., x]); i = np.arange(1, len(x) + 1); a = np.maximum(i - w, 0); return (c[i] - c[a]) / (i - a)
def candidates(m, w):
    """local maxima of m that are the largest value of the w samples before and after: known w samples later"""
    p, _ = find_peaks(m, distance=1); 
    if not len(p): return p
    pad = np.pad(m, w, constant_values=-np.inf); L = np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1); return p[m[p] >= L[p].max(1)]
def online_pt(e, sf, ref=.3, k=.3, conf=.06):
    y = fwd(np.asarray(e, float), 8., 20., sf); d = np.r_[0, np.diff(y)] * sf; m = trail(d ** 2, int(.1 * sf)); w = int(conf * sf); c = candidates(m, w); out, av = [], []; S, N = [], []; start = int(2 * sf)
    s0 = m[:start].max() if len(m) > start else m.max(); last = -10 ** 9; hl = 0.
    for p in c:
        if p < start: continue                                                       # the first 2 s only set the level
        sp = np.median(S[-8:]) if S else .5 * s0; np_ = np.median(N[-8:]) if N else .05 * sp; thr = np_ + k * (sp - np_)
        if m[p] > thr and p - last > ref * sf:
            a = max(0, p - int(.14 * sf)); r = a + int(np.argmax(np.abs(y[a:p + 1]))); out.append(r); av.append(p + w); S.append(min(m[p], 4 * sp)); last = p; hl = m[p]
        elif p - last > ref * sf: N.append(m[p])
    return np.array(out) / sf, np.array(av) / sf
def online_tm(e, sf, pre=.1, post=.1, a=.1, need=.55):
    """matched filter with a template of the past. Beat level = correlation; candidate every local maximum of the correlation; accepted if above `need` x running median of accepted correlations,
    size between a third and three times the usual one, and at least half of the usual interval after the last beat"""
    y = fwd(np.asarray(e, float), 2., 25., sf); q0, _ = online_pt(e, sf); n = len(y); A, B = int(pre * sf), int(post * sf); L = A + B + 1; first = (q0[(q0 > 1) & (q0 < 25)] * sf).astype(int)
    boot = min(int(12 * sf), n - 1); f = first[(first + B < boot) & (first > A)]
    if len(f) < 3: return online_pt(e, sf)
    E = np.stack([y[i - A:i + B + 1] for i in f]); T = np.median(E, 0); T = T - T.mean(); out, av, C, Z, RR = [int(i) for i in f], [boot] * len(f), [.8], [float(np.ptp(T))], list(np.diff(f)); X = np.lib.stride_tricks.sliding_window_view(y, L); X0 = X - X.mean(1, keepdims=True); nx = np.sqrt((X0 ** 2).sum(1)) + 1e-9; w = int(.06 * sf)
    pos = boot + w; hop = int(.5 * sf); last = out[-1]
    while pos < n:                                                                    # half a second at a time: the correlation course uses the template known at that moment
        hi = min(pos + hop, n); i = np.arange(max(0, pos - L - 2 * w), hi - L + 1); c = X0[i] @ (T / (np.sqrt((T ** 2).sum()) + 1e-9)) / nx[i]; r = i + A
        for j in range(w, len(i) - w):
            t = r[j]; known = t + B + w
            if known < pos or known >= hi or c[j] < c[j - w:j + w + 1].max(): continue
            rr = np.median(RR[-15:]) if len(RR) > 2 else .85 * sf; z = np.ptp(y[t - A:t + B + 1]); zu = np.median(Z[-15:])
            if t - last < .5 * rr or t - last < .33 * sf: continue
            if c[j] > need * np.median(C[-15:]) and .33 * zu < z < 3 * zu:
                out.append(int(t)); av.append(known); C.append(float(c[j])); Z.append(float(z)); g = t - last; last = t
                if .4 * sf < g < 1.8 * sf: RR.append(g)
                v = y[t - A:t + B + 1]; v = v - v.mean(); T = (1 - a) * T + a * v * (np.ptp(T) / (np.ptp(v) + 1e-9))
        pos = hi
    return np.array(out) / sf, np.array(av) / sf
def two_ma(e, sf, off=.02):
    x = np.asarray(e, float); x = np.clip(x, *np.percentile(x, [.05, 99.95])); y = sosfiltfilt(butter(2, [8, 20], btype="band", fs=sf, output="sos"), x); s = y ** 2; n = len(s); c = np.arange(0, n, int(sf)); w = int(5 * sf)
    top = np.interp(np.arange(n), c, [np.quantile(s[max(0, i - w):i + w], .97) for i in c]); s = np.minimum(s, 3 * top)      # single large spikes do not set the level
    box = lambda v, w: np.convolve(np.pad(v, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, "valid"); q, b = box(s, int(.12 * sf)), box(s, int(.6 * sf)); on = q > b + off * box(s, int(10 * sf)); g = np.diff(np.r_[0, on.astype(int), 0]); st, en = np.where(g == 1)[0], np.where(g == -1)[0]; o = []
    for a, z in zip(st, en):
        if z - a < .08 * sf: continue
        r = a + int(np.argmax(np.abs(y[a:z])))
        if o and r - o[-1] < .3 * sf:
            if abs(y[r]) > abs(y[o[-1]]): o[-1] = r
        else: o.append(r)
    return np.array(o) / sf
def agree(a, b, lo, hi, tol=.08):
    """beats of a and b inside [lo, hi]; the usual offset between them is taken out first. sensitivity, precision, F1, offset, r of the heart-rate courses"""
    a, b = np.sort(a), np.sort(b); a, b = a[(a >= lo) & (a <= hi)], b[(b >= lo) & (b <= hi)]
    if len(a) < 5 or len(b) < 5: return dict(f1=0., se=0., pp=0., off=np.nan, r=np.nan, na=len(a), nb=len(b))
    j = np.clip(np.searchsorted(b, a), 1, len(b) - 1); d = np.where(np.abs(b[j] - a) < np.abs(b[j - 1] - a), b[j] - a, b[j - 1] - a); h = np.histogram(d, np.arange(-.5, .51, .02)); off = h[1][h[0].argmax()] + .01; off = float(np.median(d[np.abs(d - off) < .06])) if (np.abs(d - off) < .06).any() else 0.; b2 = b - off
    j = np.clip(np.searchsorted(b2, a), 1, len(b2) - 1); da = np.minimum(np.abs(b2[j] - a), np.abs(b2[j - 1] - a)); i = np.clip(np.searchsorted(a, b2), 1, len(a) - 1); db = np.minimum(np.abs(a[i] - b2), np.abs(a[i - 1] - b2)); se, pp = float((da < tol).mean()), float((db < tol).mean())
    g = np.arange(lo + 15, hi, .8); f = lambda q: np.array([60 / np.mean(np.diff(q)[(np.diff(q) > .4) & (np.diff(q) < 1.8) & (q[1:] <= t)][-4:]) if ((np.diff(q) > .4) & (np.diff(q) < 1.8) & (q[1:] <= t)).any() else np.nan for t in g]); u, v = f(a), f(b2); k = np.isfinite(u) & np.isfinite(v)
    return dict(f1=2 * se * pp / max(se + pp, 1e-9), se=se, pp=pp, off=off, r=float(np.corrcoef(u[k], v[k])[0, 1]) if k.sum() > 20 else np.nan, na=len(a), nb=len(b), jitter=float(np.median(da[da < tol])))
