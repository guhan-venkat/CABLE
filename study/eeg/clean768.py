"""EEG of ds003768 (rest and sleep, recorded during fMRI): raw BrainVision files -> cleaned EEG at 250 Hz.  EEG only, no fMRI is read.

Raw files: 32 channels at 5 kHz, FCz reference, 0.5 uV per bit, TR 2.1 s = 10,500 samples. Two volumes run before the first trigger. Each volume's gradients start 13 ms BEFORE its trigger and pause for the
last 14 ms of the volume.

Steps, each with its source
 1 volume template     running mean of 31 volumes, subtracted from every volume (Allen et al. 2000). The first and last volumes and the two without trigger are cleaned too, also a volume in which the file breaks off.
                       The scanner clock is taken from all triggers together; without a shared clock (sub-32) templates are moved by fractions of a sample (Allen et al. 2000).
                       Samples at the amplifier's rail are bridged by a straight line. No principal components are taken from what is left: below 70 Hz they remove brain signal
                       (FMRIB plug-in, change of 31 March 2006), and nothing above 70 Hz is kept here.
 2 250 Hz, 0.5 Hz      zero-phase filters; low-pass flat to 70 Hz. No notches.
 3 cold-head pump      lines at multiples of 2.4 Hz from 12 to 67 Hz, removed with slowly changing amplitude and phase; the pump's rate, which drifts by up to 0.003 Hz within a run, is followed
                       (Rothluebbers et al. 2015 take out the same periodic signal with a template). PUMP_RATE=fixed in the environment: one rate for the whole run (the first version of the files).
 4 heartbeats          found by the median beat in the ECG and in the EEG together.
 5 heartbeat artifact  running mean of 31 beats (Allen et al. 1998), then an optimal basis set (Niazy et al. 2005: window 1.5 RR centred 210 ms after R, written from midpoint to midpoint). Two changes: the basis
                       is taken from all channels at once, and a component is used only if it is at least 3 times stronger in heartbeat windows than in windows at random times (contrast between
                       two covariances, de Cheveigne and Parra 2014). So brain rhythms, which do not wait for the heart, stay.
 6 three rounds        heartbeat, pump and movement leak into the volume template. Their running volume mean is given back, and steps 3 to 5 are done again.
 7 bad channels        at the rail in more than 5% of the samples, or unlike the prediction from the other channels in more than 40% of the 5 s windows (correlation below .75, the rule of PREP, Bigdely-Shamlo
                       et al. 2015); rebuilt by spherical splines (Perrin et al. 1989). FCz, the reference, takes part in the splines as a channel that is always zero.
The template uses volumes before and after, and the filters are zero-phase: this is cleaning of a whole recording, not a causal step. Movements are not removed.

Every choice was made on recordings with known EEG (synth768.py) and on EEG-only numbers of the real ones (quality768.py), never on fMRI. stages768.py holds the result against hand-scored sleep stages;
nothing was chosen with it. All scores, old and new cleaning, are in clean768_results.jsonl.

  python clean768.py run  OUTDIR PROCS STEM...       STEM like sub-01_task-rest_run-1 ; writes OUTDIR/sub-01_run-1.npz and OUTDIR/log/sub-01_run-1.json ; raw files in $RAWDIR or /data/raw/
  python clean768.py list OUTDIR                      table of all logs, and the runs that are still bad (rule: verdict())
Output: eeg (30 x n, volts), ecg, sfreq 250, channels, trig (s, first trigger = 0 = first sample), rpeaks (s, R waves, also outside the scan), bad (rebuilt channels), n_beats, hr (beats a minute).
"""
import sys, os, re, json, glob, time, warnings
import numpy as np
from scipy.signal import butter, sosfiltfilt, firwin, oaconvolve, find_peaks, hilbert
from scipy.ndimage import map_coordinates
from scipy.linalg import eigh
RAW = os.environ.get("RAWDIR", "/data/raw/"); FOLLOW = os.environ.get("PUMP_RATE") != "fixed"
SCALP = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8','T7','T8','P7','P8','Fz','Cz','Pz','Oz','FC1','FC2','CP1','CP2','FC5','FC6','CP5','CP6','TP9','TP10']
FS, TR, PRE, Q, fs = 5000, 10500, 100, 20, 250        # raw rate, volume, samples before a trigger where its epoch starts, 5000/250, output rate
NV, NB = 31, 31                                       # volumes and beats in the running means
sos = lambda kind, *f, n=2: butter(n, list(f) if len(f) > 1 else f[0], kind, fs=fs, output="sos")
band = lambda x, lo, hi, n=2: sosfiltfilt(sos("band", lo, hi, n=n), x, axis=-1)
hp = lambda x: sosfiltfilt(sos("high", .5), x, axis=-1)


# ---------------------------------------------------------------------------------------------------------------- 1, 2: raw file, clock, volume template
def read(stem, raw=None):
    """Samples (memory map, n x 32), channel names, trigger positions. The .eeg file is opened by its own name: the header of sub-16 rest run 1 has a typing error there."""
    raw = raw or RAW; h, m = (open(raw + stem + "_eeg" + e, encoding="utf-8", errors="replace").read() for e in (".vhdr", ".vmrk"))
    names = re.findall(r"^Ch\d+=([^,]+),", h, re.M); pos = np.array([int(a) for d, a in re.findall(r"^Mk\d+=[^,]*,([^,]*),(\d+),", m, re.M) if d.strip() == "R128"]) - 1
    assert "INT_16" in h and "MULTIPLEXED" in h and re.search(r"SamplingInterval=200\b", h) and len(names) == 32 and set(re.findall(r"^Ch\d+=[^,]*,[^,]*,([\d.]+),", h, re.M)) == {"0.5"}
    n = os.path.getsize(raw + stem + "_eeg.eeg") // 64; X = np.memmap(raw + stem + "_eeg.eeg", dtype="<i2", mode="r", shape=(n, 32)); return X, names, pos[pos < n]
def clock(pos, n):
    """Start p0 and period P of the volumes on the sample grid, and the numbers K of all volumes that lie in the file (from -2: the two without trigger)."""
    k = np.arange(len(pos)); P, p0 = np.polyfit(k, pos, 1)
    if abs(P - TR) * len(pos) < 1.5: P = float(TR); p0 = float(np.floor(np.median(pos - k * TR) + .5))       # shared clock: the grid is exact, single triggers scatter by one sample
    return p0, P, np.array([j for j in range(-2, len(pos)) if 0 <= p0 + j * P - PRE < n])
def box(x, L):
    c = np.cumsum(np.r_[0., x]); i = np.arange(len(x)); a = np.maximum(i - L // 2, 0); b = np.minimum(i + (L + 1) // 2, len(x)); return (c[b] - c[a]) / (b - a)
def shift(E, d):
    """E(t) -> E(t + d), d samples, one value per row; the straight line between the ends is set aside."""
    L = E.shape[-1]; a, b = E[:, :1], E[:, -1:]; l = a + (b - a) * np.linspace(0, 1, L); return np.fft.irfft(np.fft.rfft(E - l) * np.exp(2j * np.pi * np.fft.rfftfreq(L) * np.asarray(d)[:, None]), L) + l
def windows(n, w): w = min(w, n); lo = np.clip(np.arange(n) - w // 2, 0, n - w); return lo, lo + w                     # w neighbours, held at the ends
def running(E, w): lo, hi = windows(len(E), w); c = np.cumsum(np.vstack([np.zeros((1, E.shape[1])), E]), 0); return (c[hi] - c[lo]) / (hi - lo)[:, None]
def template(x, start, L):
    """Running volume mean of x on the time axis. start: beginnings of the volumes in samples, may be fractions."""
    s = np.round(start).astype(int); d = start - s; same = np.all(np.abs(d) < 1e-3); E = np.stack([x[i:i + L] for i in s]); T = running(E if same else shift(E, d), NV); T = T if same else shift(T, -d); out = np.zeros_like(x)
    for j, i in enumerate(s):
        e = s[j + 1] if j + 1 < len(s) else i + L; m = min(e - i, L); out[i:i + m] = T[j, :m]; out[i + m:e] = T[j, -1]     # without a shared clock one sample more now and then
    return out
def bridge(y, rail, start):
    """Samples at the rail are missing data. A phase of the volume that is clipped in one volume of the averaging window is bridged in all volumes of that window."""
    if not rail.any(): return y
    s = np.round(start).astype(int); g = rail.copy(); G = running(np.stack([rail[i:i + TR] for i in s]).astype(float), NV) > 1e-9
    for j, i in enumerate(s): g[i:i + TR] |= G[j]
    g = np.convolve(g, np.ones(5), "same") > 0; i = np.arange(len(y)); return np.interp(i, i[~g], y[~g]) if (~g).any() else 0 * y
LP = firwin(1201, 85., window=("kaiser", 9.), fs=FS)                                                                   # flat to 70 Hz, -90 dB from 100 Hz
def gradient(X, pos, margin=20., rail=True):
    """All 32 channels at 250 Hz in uV, about 20 s longer than the scan on both sides. Sample m0 lies on the first trigger. Also the share of samples at the rail."""
    n = len(X); p0, P, K = clock(pos, n); a = max(0, int(p0 - 2 * P - PRE - margin * FS)); b = min(n, int(p0 + len(pos) * P + margin * FS)); a += (int(round(p0)) - a) % Q; st = p0 - a + K * P - PRE; gap = max(0, int(np.ceil(st[-1])) + TR + 1 - (b - a)); Y, clip = [], []
    for c in range(X.shape[1]):
        r = np.asarray(X[a:b, c]); f = (r >= 32767) | (r <= -32767); x = r * .5
        if gap: x = np.r_[x, x[len(x) - TR:len(x) - TR + gap]]; f = np.r_[f, f[len(f) - TR:len(f) - TR + gap]]            # the file breaks off inside its last volume (sub-16, sleep 2 to 5): the missing rest is lent by the volume before and cut off again below
        x = x - box(box(x, TR), TR); y = x - template(x, st, TR); y = bridge(y, f, st) if rail else y                     # drift: a mean over one volume holds no gradient artifact
        Y.append(oaconvolve(np.pad(y, 600, mode="edge"), LP, mode="valid")[::Q][:(b - a + Q - 1) // Q]); clip.append(float(f[int(st[0]):int(st[-1]) + TR].mean()))
    i0 = int(round(p0)) - a; assert i0 % Q == 0
    return np.array(Y), i0 // Q, dict(p0=p0, P=P, K=K, clip=np.array(clip))


# ---------------------------------------------------------------------------------------------------------------- 3: cold-head pump
def pump_rate(Y, nf=1 << 20):
    """Rate of the pump in Hz (peak of the summed log power at its multiples 8 to 20) and how far these peaks stand above their surroundings."""
    X = Y[:, :150000]; X = X * np.hanning(X.shape[1]); S = np.abs(np.fft.rfft(X, nf, axis=1)[:, :int(50 / fs * nf)]) ** 2; f0 = np.arange(2.396, 2.404, .0001); v = np.zeros(len(f0))
    for k in range(8, 21): i0, i1 = int((k * 2.4 - 1) / fs * nf), int((k * 2.4 + 1) / fs * nf); s = np.median(S[:, i0:i1] / np.median(S[:, i0:i1], axis=1, keepdims=True), 0); v += np.log(s[np.round(k * f0 / fs * nf).astype(int) - i0])
    return float(f0[v.argmax()]), float(np.exp(v.max() / 13))
def pump_turns(Y, f0, w=50000, hop=12500):
    """Turns of the pump at every sample. Its rate drifts by up to 0.002 Hz within a run, so it is read in windows of 200 s, every 50 s; windows without clear lines take the rate of their neighbours."""
    n = Y.shape[1]; s = np.arange(0, max(n - w, 0) + 1, hop); q = np.array([pump_rate(Y[:, i:i + w], 1 << 18) for i in s]); ok = q[:, 1] > 10; return np.cumsum(np.interp(np.arange(n), s[ok] + w / 2, q[ok, 0]) if ok.any() else np.full(n, f0)) / fs
def pump(Y, turns, W=20.):
    """The pump's part of Y: every multiple from 12 to 67 Hz with amplitude and phase averaged over a Hann window of W seconds."""
    n = Y.shape[1]; w = np.hanning(int(W * fs) // 2 * 2 + 3)[1:-1]; m = 1 << int(np.ceil(np.log2(n + len(w)))); F = np.fft.fft(w, m); h = len(w) // 2; out = np.zeros_like(Y); den = np.fft.ifft(np.fft.fft(np.ones(n), m) * F).real[h:h + n]
    for k in range(5, 29): c = np.exp(-2j * np.pi * k * turns); out += 2 * np.real(np.fft.ifft(np.fft.fft(Y * c, m, axis=1) * F, axis=1)[:, h:h + n] / den * np.conj(c))
    return out


# ---------------------------------------------------------------------------------------------------------------- 4: heartbeats
def ungate(e, m0, k, it=3):
    """The ECG amplifier swells in the strong gradient lobes of every slice. Divide by one gain per phase of the slice (15 samples)."""
    n = len(e); x = hp(e); t = (np.arange(n) - m0) * float(Q) + PRE; ph = (t % k["P"] / 300 * 15).astype(int) % 15; ins = (t >= k["K"][0] * k["P"]) & (t < (k["K"][-1] + 1) * k["P"]); g = np.ones(15); low = sos("low", 8., n=3)
    for _ in range(it): y = x.copy(); y[ins] /= g[ph[ins]]; s = sosfiltfilt(low, y); g = np.array([(x[ins & (ph == j)] * s[ins & (ph == j)]).sum() / (s[ins & (ph == j)] ** 2).sum() for j in range(15)]); g /= np.sort(g)[:7].mean()
    x[ins] /= g[ph[ins]]; return x
def ncc(x, T, pre):
    """Correlation of the template with x at every sample; the template's sample `pre` lies on that sample."""
    L = len(T); t = T - T.mean(); t = t / (np.sqrt((t ** 2).sum()) + 1e-12); p = np.pad(x, (pre, L - 1 - pre)); c1, c2 = np.cumsum(np.r_[0, p]), np.cumsum(np.r_[0, p ** 2]); m = c1[L:] - c1[:-L]; return np.correlate(p, t, "valid") / np.sqrt(np.maximum(c2[L:] - c2[:-L] - m * m / L, 1e-12))
def path(c, T, lam=6.):
    """Best chain of peaks of the correlation course c: every beat adds its correlation, every interval pays lam * log(interval / usual interval)^2."""
    p, _ = find_peaks(c, height=.05); s = c[p]; S = s.copy(); B = np.full(len(p), -1); lo = 0
    for j in range(len(p)):
        U = T[p[j]]
        while p[j] - p[lo] > 2.3 * U: lo += 1
        i = np.arange(lo, j); d = (p[j] - p[i]) / U; i, d = i[d > .4], d[d > .4]
        if len(i): v = S[i] - lam * np.log(d) ** 2; k = int(v.argmax()); S[j] = s[j] + v[k]; B[j] = i[k]
    q = np.flatnonzero(p > p[-1] - 1.2 * T[p[-1]]); e = q[S[q].argmax()]; o = []
    while e >= 0: o.append(p[e]); e = B[e]
    return np.array(o[::-1])
def usual(b, n, T0, w=15):
    """Usual interval at every sample: median of the 31 intervals around it."""
    if len(b) < 5: return np.full(n, float(T0))
    r = np.diff(b); return np.interp(np.arange(n), (b[1:] + b[:-1]) / 2., [np.median(r[max(0, k - w):k + w + 1]) for k in range(len(r))])
def one_beats(x, T0, a, b, pre=75, post=110):
    z = band(x if np.mean(x[a:b] ** 3) > 0 else -x, 1., 12.); n = len(x); p, _ = find_peaks(z, distance=int(.6 * T0)); p = p[(p > 100) & (p < n - 150)]; last = None
    for k in range(6):                                                                                                 # median beat -> correlation -> best chain, until nothing moves
        q = p[(p >= a) & (p < b) & (p - pre >= 0) & (p + post <= n)]; E = np.stack([x[i - pre:i + post] for i in q]); M = np.median(E, 0)
        if k: r = np.array([np.corrcoef(v, M)[0, 1] for v in E]); M = np.median(E[r >= np.median(r)], 0)
        c = ncc(x, M, pre); p = path(c, usual(p, n, T0) if k > 1 else np.full(n, float(T0))); p = p[(p - pre >= 0) & (p + post <= n)]
        if last is not None and len(last) == len(p) and np.all(np.abs(last - p) <= 1): break
        last = p
    return p, c
def rate(x, a, b):
    """Usual beat interval from the autocorrelation in 20 s windows, 35 to 120 beats a minute."""
    o = []
    for s in range(a, b - 4999, 2500):
        v = x[s:s + 5000]; m = 4 * np.median(np.abs(v)) + 1e-9; v = np.clip(v, -m, m); f = np.fft.rfft(v - v.mean(), 10000); r = np.fft.irfft(np.abs(f) ** 2)[:500]; r = r / r[0] / (1 - np.arange(500) / 5000); p, _ = find_peaks(r[125:425])
        if len(p): q = p + 125; h = r[q]; t = q[h.argmax()]; half = [c for c in q if abs(c - t / 2) < .06 * t and r[c] > .7 * h.max()]; o.append(half[0] if half else t)
    return float(np.median(o)) if o else 220.
def beats1(x, a, b, lo, hi):
    """Beats of one signal. The interval from the autocorrelation, its double and its half are tried; the best mean correlation wins, less the share of equally good peaks that it leaves out."""
    x = band(x, lo, hi); x = np.clip(x / (1.4826 * np.median(np.abs(x[a:b])) + 1e-12), -12, 12); T0 = rate(x, a, b); best = None
    for T in (T0, 2 * T0, T0 / 2):
        if not 120 <= T <= 440: continue
        p, c = one_beats(x, T, a, b); q = p[(p >= a) & (p < b)]; k, _ = find_peaks(c[a:b], height=.8 * np.median(c[q])); left = sum(np.min(np.abs(q - j)) > .3 * T for j in k + a); s = c[q].mean() - max(0, left / (left + len(q)) - .03)
        if best is None or s > best[0] + .02: best = (s, p, c, T)
    return best[1:] + (x,)
def heartbeats(ecg, Y, a, b):
    """R times (samples, fractions) from the ECG and the EEG's strongest 2 to 12 Hz component together, the correlation of every beat, and checks."""
    Z = band(Y, 2., 12.); s = np.median(np.abs(Z[:, a:b]), 1)[:, None]; Z = np.clip(Z, -8 * s, 8 * s); v = np.linalg.eigh(np.cov(Z[:, a:b]))[1][:, -1] @ Z; n = len(v)
    p1, c1, T1, x1 = beats1(ecg, a, b, 1., 30.); p2, c2, T2, x2 = beats1(v, a, b, 1., 15.); mean = lambda p, c: max(c[p[(p >= a) & (p < b)]].mean(), .05); w1, w2 = mean(p1, c1), mean(p2, c2)
    if abs(np.log(T1 / T2)) > .35:                                                                                     # they disagree on the rate: the better one decides
        if w1 >= w2: p2, c2 = one_beats(x2, T1, a, b); w2 = mean(p2, c2)
        else: p1, c1 = one_beats(x1, T2, a, b); w1 = mean(p1, c1)
    q = p1[(p1 >= a) & (p1 < b)]; L = np.arange(-100, 150); l = int(L[np.argmax([np.clip(c2[np.clip(q + j, 0, n - 1)], 0, 1).mean() for j in L])]); c = (w1 ** 2 * c1 + w2 ** 2 * np.roll(c2, -l)) / (w1 ** 2 + w2 ** 2)
    T = np.median(np.diff(p1 if w1 > w2 else p2)); p = path(c, np.full(n, T))
    for _ in range(3): p = path(c, usual(p, n, T))
    p = p[(p > 1) & (p < n - 2)]; d = np.clip(.5 * (c[p - 1] - c[p + 1]) / (c[p - 1] - 2 * c[p] + c[p + 1] - 1e-12), -.5, .5)
    # the R wave: earliest peak of the median beat, 8 to 30 Hz, with at least 60% of the largest one's height
    q = p[(p > a + 125) & (p < b - 100)]; m = np.abs(hilbert(np.median(band(ecg, 8., 30.)[q[:, None] + np.arange(-125, 100)], 0))); k, _ = find_peaks(m, height=.6 * m.max()); R = int(k[0]) - 125 if len(k) else 0
    near = lambda u: np.mean([np.min(np.abs(u - j)) <= 25 for j in q]); r = np.diff(p[(p >= a) & (p < b)]); us = usual(p, n, T)[p[(p >= a) & (p < b)][1:]]
    info = dict(n_beats=int(((p + R >= a) & (p + R < b)).sum()), hr=round(60 * fs / float(np.median(r)), 1), short=int((r < .7 * us).sum()), long=int((r > 1.4 * us).sum()), weak=round(float((c[q] < .5).mean()), 3), corr_ecg=round(float(w1), 2), corr_eeg=round(float(w2), 2), both=round(float(min(near(p1), near(p2 - l))), 3))
    return p + d + R, info


# ---------------------------------------------------------------------------------------------------------------- 5: heartbeat artifact
cut = lambda Y, c, tau: np.stack([map_coordinates(y, [c[:, None] + tau], order=3, mode="nearest") for y in Y])           # channels x beats x time
flat = lambda E: E - E.mean(2, keepdims=True)
def loud(E): v = np.sqrt(np.median(flat(E) ** 2, 0).mean(1)); return v < 2.5 * np.median(v)                              # beats that are not blown up by movement
def basis(Q3, Yr, c, tau, use, ratio, m=40):
    """Components of the beats, common to all channels, at least `ratio` times stronger there than at random times. Q3: beats without their running mean, Yr: the same signal on the time axis."""
    C, K, L = Q3.shape; flatten = lambda E: E.transpose(1, 0, 2).reshape(len(E[0]), -1); X = flatten(Q3); U = X[use]; m = min(m, len(U) // 4); V = U.T @ np.linalg.eigh(U @ U.T)[1][:, ::-1][:, :m]; V /= np.sqrt((V ** 2).sum(0)); rng = np.random.default_rng(0); rr = np.median(np.diff(c)); S = []
    for _ in range(2): r = np.clip(c + rng.uniform(-rr / 2, rr / 2, K), tau[-1] + 3, Yr.shape[1] - tau[-1] - 4); R = flat(cut(Yr, r, tau)); S.append((flatten(R) @ V)[loud(R) & use])
    A = X @ V; S = np.concatenate(S); Ca, Cb = A[use].T @ A[use] / use.sum(), S.T @ S / len(S); lam, W = eigh(Ca, Cb + 1e-3 * np.trace(Cb) / m * np.eye(m)); W = W[:, lam >= ratio]
    if W.shape[1] == 0: return np.zeros_like(Q3), 0
    z = A @ W; B = np.linalg.lstsq(z[use], A[use], rcond=None)[0]; s = 5 * z[use].std(0); return ((np.clip(z, -s, s) @ B) @ V.T).reshape(K, C, L).transpose(1, 0, 2), W.shape[1]
def weave(A, c, tau, n, fade=12):
    """Beats back on the time axis, from midpoint to midpoint between neighbours, with cross-fades of 2 * fade samples. No steps."""
    H = tau[-1]; out = np.zeros((len(A), n)); mid = np.r_[c[0] - H + fade, (c[1:] + c[:-1]) / 2, c[-1] + H - fade]
    for k in range(len(c)):
        lo, hi = max(mid[k], c[k] - H + fade), min(mid[k + 1], c[k] + H - fade); i = np.arange(int(np.ceil(lo - fade)), int(hi + fade) + 1); i = i[(i >= 0) & (i < n)]; u = np.sin(np.clip(np.minimum(i - lo + fade, hi + fade - i) / (2 * fade), 0, 1) * np.pi / 2) ** 2
        p = i - c[k] + H; a, b = max(0, int(p[0]) - 3), int(p[-1]) + 5; out[:, i] += u * np.stack([map_coordinates(v[a:b], [p - a], order=3, mode="nearest") for v in A[:, k]])
    return out
def heart(Y, r, a, b, ratio=3.):
    """The heartbeat artifact in Y. r: R times, a..b: the scan; means and basis come from beats inside it."""
    n = Y.shape[1]; H = int(round(.75 * np.median(np.diff(r)))); c = r + .21 * fs; c = c[(c > H + 2) & (c < n - H - 3)]; tau = np.arange(-H, H + 1); E = flat(cut(Y, c, tau)); use = loud(E) & (c >= a) & (c < b); C, K, L = E.shape
    u = np.flatnonzero(use); N = min(NB, len(u)); W = np.zeros((K, K))
    for k in range(K): W[k, u[np.clip(np.searchsorted(u, k) - N // 2, 0, len(u) - N) + np.arange(N)]] = 1 / N          # the 31 usable beats around beat k
    M = (W @ E.transpose(1, 0, 2).reshape(K, -1)).reshape(K, C, L).transpose(1, 0, 2); q = 0
    if ratio: B, q = basis(flat(E - M), Y - weave(M, c, tau, n), c, tau, use, ratio); M = M + B
    return weave(M, c, tau, n), q


# ---------------------------------------------------------------------------------------------------------------- 6: rounds,  7: bad channels
def volume_mean(h, m0, k):
    """What the 31-volume template takes out of a signal h (channels x time, 250 Hz)."""
    st = m0 + (k["K"] * k["P"] - PRE) / Q; n, L = h.shape[1], TR // Q; gap = max(0, int(st[-1]) + L + 2 - n); h = np.concatenate([h, h[:, n - L:n - L + gap]], 1); return np.stack([template(v, st, L) for v in h])[:, :n]
def moved(C, m0, k):
    """C where a volume is more than 3 times louder (1 to 30 Hz) than the channel's median volume, zero elsewhere; and the share of such volumes."""
    s = np.round(m0 + (k["K"] * k["P"] - PRE) / Q).astype(int); v = band(C, 1., 30.); r = np.stack([np.sqrt((v[:, i:i + 525] ** 2).mean(1)) for i in s], 1); f = r > 3 * np.median(r, 1, keepdims=True); out = np.zeros_like(C)
    for c, j in zip(*np.nonzero(f)): out[c, s[j]:s[j] + 525] = C[c, s[j]:s[j] + 525]
    return out, float((np.median(r / (np.median(r, 1, keepdims=True) + 1e-9), 0) > 3).mean())
def splines(names, good):
    """Matrix that predicts every channel from the good ones: spherical splines on the 10-05 positions. FCz, the reference, takes part as a channel that is always zero."""
    import mne
    from mne.channels.interpolation import _make_interpolation_matrix as mat
    P = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]; from mne.bem import _fit_sphere
    xyz = np.array([P[c] for c in list(names) + ["FCz"]]); o = _fit_sphere(np.array([v for c, v in P.items() if re.fullmatch(r"(Fp|AF|F|FC|FT|C|T|CP|TP|P|PO|O|I)(z|\d+)", c)]))[1]; xyz = xyz - o; g = np.r_[np.flatnonzero(good), len(names)]
    return lambda i: mat(xyz[np.setdiff1d(g, [i])], xyz[[i]])[0], g
def predict(C, good, idx=None):
    """Every channel (or those in idx) predicted from the other good channels."""
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); f, g = splines(SCALP, good)
    Z = np.vstack([C, np.zeros((1, C.shape[1]))]); return np.stack([f(i) @ Z[np.setdiff1d(g, [i])] for i in (range(len(C)) if idx is None else idx)])
RAIL, CORR, SHARE = .05, .75, .4
def channel_stats(C, good, a, b):
    """Per channel: loudness (1 to 30 Hz) over the channels' median, loudness over the prediction from the others, median correlation with it, and the share of 5 s windows in which that correlation is below .75."""
    v = band(C, 1., 30.)[:, a:b]; p = predict(v, good); n = v.shape[1] // 1250 * 1250; w = lambda x: x[:, :n].reshape(len(x), -1, 1250); u, q = (x - x.mean(2, keepdims=True) for x in (w(v), w(p))); su, sq = np.sqrt((u ** 2).mean(2)), np.sqrt((q ** 2).mean(2)); r = (u * q).mean(2) / (su * sq + 1e-9)
    s = np.median(su, 1); return s / np.median(s[good]), np.median(su / (sq + 1e-9), 1), np.median(r, 1), (r < CORR).mean(1)
def bad_channels(C, clip, good, a, b):
    """At the rail in more than 5% of the samples, or unlike the prediction from the others (correlation below .75) in more than 40% of the windows (the rule of PREP). The worst goes first, then all are judged again without it."""
    good = good & (clip <= RAIL); why = {c: "rail" for c, v in zip(SCALP, clip) if v > RAIL}
    while True:
        *o, f = channel_stats(C, good, a, b); g = np.where(good, f - 1e-3 * o[2], -1); i = int(g.argmax())
        if f[i] <= SHARE or not good[i] or good.sum() < 16: return why, *o, f
        why[SCALP[i]] = "unlike"; good = good.copy(); good[i] = False
def clean(X, names, pos, ratio=3., rounds=3, use_pump=True, rail=True):
    """Whole chain. Returns the cleaned scalp EEG (30 x n, uV) from the first trigger on, the ECG, R times in s, bad channels, the log, and the parts (for tests)."""
    t0 = time.time(); Y, m0, k = gradient(X, pos, rail=rail); ix = [names.index(c) for c in SCALP]; clip = k["clip"][ix]; ecg = ungate(Y[names.index("ECG")], m0, k); C0 = hp(Y[ix]); n = C0.shape[1]
    a = m0; b = m0 + min(int(round((pos[-1] + TR) * fs / FS)) - int(round(pos[0] * fs / FS)), n - m0)                  # the scan
    s = np.median(np.abs(C0[:, a:b]), 1); good = (clip <= RAIL) & (s > .03 * np.median(s)) & (s < 30 * np.median(s)); why = {c: "rail" if v > RAIL else "dead" for c, v, ok in zip(SCALP, clip, good) if not ok}; back = h = np.zeros_like(C0)
    for i in range(rounds):                                                                                              # first round: with the leak; then without
        g = np.flatnonzero(good); Z = C0 + hp(volume_mean(back, m0, k)) if i else C0; f0, peak = pump_rate((Z - h)[g]); turns = pump_turns((Z - h)[g], f0) if FOLLOW else f0 * np.arange(n) / fs; p = pump(Z - h, turns) if use_pump and peak > 10 else np.zeros_like(Z)
        r, beats = heartbeats(ecg, (Z - p)[g], a, b); h = np.zeros_like(C0); h[g], q = heart((Z - p)[g], r, a, b, ratio); C = Z - p - h; mv, share = moved(C, m0, k); mv[~good] = 0; back = h + p + mv
        new, *stats = bad_channels(C, clip, good, a, b); why = {**new, **why}; good = np.array([c not in why for c in SCALP])
    bad = [c for c in SCALP if c in why]; j = np.flatnonzero(~good)
    if len(j): C[j] = predict(C, good, j)
    log = dict(beats, pump_hz=round(f0, 4), pump_peak=round(peak), pump_drift=round(float(np.ptp(np.diff(turns))) * fs, 4), comps=int(q), moved=round(share, 4), volumes=len(k["K"]), period=round(k["P"], 3), bad={c: why[c] for c in bad}, clip={c: round(float(v), 4) for c, v in zip(SCALP, clip) if v > 5e-4})
    log.update({t: np.round(v, 2).tolist() for t, v in zip(("loudness", "to_pred", "corr_pred", "unlike"), stats)}, seconds=round(time.time() - t0)); return C[:, a:b], ecg[a:b], (r - m0) / fs, bad, log, dict(C=C, m0=m0, r=r, Z=Z, p=p, h=h, k=k)


# ---------------------------------------------------------------------------------------------------------------- run
LIMITS = dict(rebuilt=6, moved=.10, over500=.12, beats=.90, weak=.10, heart=.15)
def verdict(g):
    """Reasons why a run is still bad after cleaning (empty: fine). More than 6 of 30 channels rebuilt; more than 10% of the volumes 3 times louder than the usual one (movement); more than 12% of the 2 s windows beyond 500 uV;
    ECG and EEG agree on fewer than 90% of the beats, or more than 10% of the beats do not look like a beat; more than 15% of theta or alpha power (median channel) still comes and goes with the heart."""
    L, q = LIMITS, g["quality"]; t = dict(channels=len(g["bad"]) > L["rebuilt"], movement=g["moved"] > L["moved"] or q["over500"] > L["over500"], beats=g["both"] < L["beats"] or g["weak"] > L["weak"], heart=max(q["heart"][1:3]) > L["heart"]); return [k for k, v in t.items() if v]
def one(a):
    stem, out = a; sub, run = re.fullmatch(r"(sub-\d+)_task-\w+?_run-(\d+)", stem).groups(); f = f"{out}/{sub}_run-{run}.npz"
    try:
        from quality768 import quality
        warnings.filterwarnings("ignore"); X, names, pos = read(stem); Y, ecg, r, bad, log, _ = clean(X, names, pos); os.makedirs(out + "/log", exist_ok=True)
        np.savez_compressed(f + ".part.npz", eeg=(Y * 1e-6).astype(np.float32), ecg=(ecg * 1e-6).astype(np.float32), sfreq=250., channels=np.array(SCALP), trig=(pos - pos[0]) / float(FS), rpeaks=r, bad=np.array(bad, dtype="U4"), n_beats=log["n_beats"], hr=log["hr"])
        log = dict(stem=stem, n=Y.shape[1], triggers=len(pos), **log, quality=quality(Y, r * fs, log["pump_hz"], len(pos))); log["still_bad"] = verdict(log); json.dump(log, open(f"{out}/log/{sub}_run-{run}.json", "w"), default=float); os.replace(f + ".part.npz", f); return json.dumps(log, default=float)
    except Exception as e:
        import traceback; return json.dumps(dict(stem=stem, error=repr(e), at=traceback.format_exc()[-600:]))
def table(out):
    R = [json.load(open(f)) for f in sorted(glob.glob(out + "/log/*.json"), key=lambda f: [int(k) for k in re.findall(r"\d+", os.path.basename(f))])]
    print("run            beats  rate | moved >500uV | power tied to the heart, %: delta theta alpha beta | loudness, uV: delta theta alpha beta | rebuilt channels | still bad")
    for g in R: q = g["quality"]; print(f"{g['stem'].replace('_task-', ' ').replace('_run-', ' '):15s} {g['n_beats']:5d} {g['hr']:5.1f} | {100 * g['moved']:4.1f} {100 * q['over500']:4.1f} |", *(f"{100 * v:4.0f}" for v in q["heart"]), "|", *(f"{v:5.1f}" for v in q["rms"][:4]), "|", " ".join(f"{c}:{w}" for c, w in g["bad"].items()) or "-", "|", " ".join(g["still_bad"]) or "-")
    print(len(R), "runs,", sum(bool(g["still_bad"]) for g in R), "still bad:", ", ".join(g["stem"].replace("_task", "").replace("_run", "") for g in R if g["still_bad"]))
if __name__ == "__main__" and len(sys.argv) > 2:
    if sys.argv[1] == "run":
        from multiprocessing import Pool
        with Pool(int(sys.argv[3]), maxtasksperchild=4) as p:
            for line in p.imap_unordered(one, [(s, sys.argv[2]) for s in sys.argv[4:]]): print(line, flush=True)
        print("CLEAN_DONE", len(sys.argv) - 4)
    if sys.argv[1] == "list": table(sys.argv[2])
