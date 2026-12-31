"""Recordings with a known EEG, to test clean768.py from the raw file on.

 file = known EEG           a person recorded outside the scanner (LEMON, Babayan et al. 2019, preprocessed, FCz reference). drowsy: theta comes and goes and alpha fades with it; sleep: delta and theta waves in bouts, little alpha
      + gradient artifact   of a real run: mean volume plus 10 patterns of change over the volumes, their time courses taken above 100 Hz, where there is no EEG
      + heartbeat artifact  of a real run, taken out by a model that shares nothing with the removal in clean768.py: slowly changing mean beat, parts that follow the RR interval and the ECG's height, the size and delay of every beat,
                            and the beat-locked rest of the 4 most beat-locked spatial components
      + cold-head pump, drift below 0.4 Hz, ECG and EOG channels as recorded in that run
 The run's own movements are not wanted in the known part: change patterns are high-passed at 8 Hz, and volumes in which the person moved are listed in the truth file (`moved`) and left out of the scores.

  python synth768.py make OUTDIR NAME SOURCE_STEM LEMON_SUB alert|drowsy|sleep SEED      writes NAME_eeg.{eeg,vhdr,vmrk} and NAME_truth.npz
  python synth768.py score NAME OUTDIR FILE.npz                                          correlation of the 2 s log power courses with the truth"""
import sys, os, re, json, warnings
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly, oaconvolve
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.linalg import eigh
import clean768 as c7
NG = 10; LEMON = os.environ.get("LEMON", "/data/eeg2_dev/lemon/"); BANDS = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30))
hp = lambda x, f: sosfiltfilt(butter(2, f, "high", fs=250, output="sos"), x, axis=-1); lp = lambda x, f: sosfiltfilt(butter(4, f, fs=250, output="sos"), x, axis=-1)
def heart(Y, b, ecg):
    """Y: 30 x T, uV, 0.5 to 40 Hz; b: R times in samples. The heartbeat artifact alone."""
    n = Y.shape[1]; b = b[(b > 80) & (b < n - 440)]; rr = np.diff(b); R = np.median(rr); c = b + 52.; pre, post = int(.62 * R), int(.95 * R); tau = np.arange(-pre, post); K = len(b); E = np.stack([map_coordinates(y, [c[:, None] + tau], order=3, mode="nearest") for y in Y], 1); E = E - E.mean(2, keepdims=True)      # beats x channels x time
    amp = np.array([np.ptp(ecg[int(q) - 15:int(q) + 100]) for q in b]); z = lambda v: np.clip((v - np.median(v)) / (1.4826 * np.median(np.abs(v - np.median(v))) + 1e-9), -3, 3); r0 = np.r_[rr[0], rr]; r1 = np.r_[r0[0], r0[:-1]]; r2 = np.r_[rr, rr[-1]]; Z = np.c_[z(r0), z(r1), z(r2), z(amp)]; Z = Z - Z.mean(0)
    good = np.sqrt((E ** 2).mean((1, 2))); good = good < 2.5 * np.median(good); w = np.exp(-.5 * ((np.arange(K)[:, None] - np.arange(K)[None]) / 12.) ** 2) * good; w /= w.sum(1, keepdims=True); M = np.einsum("kj,jct->kct", w, E); D = E - M; B = np.linalg.lstsq(Z[good], D[good].reshape(good.sum(), -1), rcond=None)[0]; A = M + (Z @ B).reshape(E.shape)
    dA = np.gradient(A, axis=2); num = lambda P: (E * P).sum((1, 2)); aa, ab, bb = (A * A).sum((1, 2)), (A * dA).sum((1, 2)), (dA * dA).sum((1, 2)); y1, y2 = num(A), num(dA); det = aa * bb - ab ** 2; g = np.clip((y1 * bb - y2 * ab) / det, .3, 1.8); l = np.clip((y2 * aa - y1 * ab) / det, -8, 8); A = g[:, None, None] * A + l[:, None, None] * dA
    Q = E - A; Q[~good] = 0; v = gaussian_filter1d((A[good] ** 2).mean((0, 1)), 6); act = v > np.quantile(v, .6); qui = v < np.quantile(v, .25); cov = lambda m: np.einsum("kct,kdt->cd", Q[:, :, m], Q[:, :, m]) / m.sum() / K; Ca, Cq = cov(act), cov(qui); ew, W = eigh(Ca, Cq + 1e-2 * np.trace(Cq) / 30 * np.eye(30)); W = W[:, ::-1][:, :4]; ew = ew[::-1][:4]
    P = np.linalg.pinv(W.T) * np.sqrt(np.clip(1 - 1 / np.maximum(ew, 1.), 0, 1)); keep = ew > 1.5; gate = np.clip((v - np.quantile(v, .25)) / (np.quantile(v, .75) - np.quantile(v, .25)), 0, 1); A = A + (np.einsum("cd,kdt->kct", P[:, keep] @ W[:, keep].T, Q) * gate if keep.any() else 0)     # each component less its share in the quiet part of the beat (ordinary EEG)
    out = np.zeros_like(Y); mid = np.r_[c[0] - pre + 12, (c[1:] + c[:-1]) / 2, c[-1] + post - 12]
    for k in range(K): i = np.arange(int(np.ceil(max(mid[k] - 5, c[k] - pre))), int(np.floor(min(mid[k + 1] + 5, c[k] + post - 1))) + 1); u = np.clip(np.minimum((i - (mid[k] - 5)) / 10, ((mid[k + 1] + 5) - i) / 10), 0, 1); out[:, i] += u * np.stack([np.interp(i - c[k] + pre, np.arange(len(tau)), a) for a in A[k]])
    return out, dict(rr=round(float(R) / 250, 3), size_sd=round(float(g.std()), 3), delay_sd_ms=round(float(l.std() * 4), 1))
def eeg(sub, kind, n, rng):
    import mne; X = []; mp = dict(TP9="TP7", TP10="TP8"); q30 = [mp.get(q, q) for q in c7.SCALP]
    for c in ("EC", "EO"):
        r = mne.io.read_raw_eeglab(f"{LEMON}sub-{sub}_{c}.set", preload=True, verbose="ERROR"); miss = [q for q in q30 if q not in r.ch_names]
        if miss: r = mne.io.RawArray(np.vstack([r.get_data(), np.zeros((len(miss), r.n_times))]), mne.create_info(r.ch_names + miss, 250., "eeg"), verbose="ERROR"); r.set_montage("standard_1005", verbose="ERROR"); r.info["bads"] = miss; r.interpolate_bads(verbose="ERROR")
        X.append(r.get_data(picks=q30) * 1e6)
    join = lambda a, b: (lambda w: np.concatenate([a[:, :-125], a[:, -125:] * (1 - w) + b[:, :125] * w, b[:, 125:]], 1))(np.linspace(0, 1, 125)); x = join(*X)
    while x.shape[1] < n: x = join(x, x)
    x = np.clip(x[:, :n], -250, 250); s = lambda lo, hi: (lambda v: v / v.std())(sosfiltfilt(butter(2, [lo, hi], "band", fs=250, output="sos"), rng.normal(size=n))); b = lambda lo, hi: sosfiltfilt(butter(3, [lo, hi], "band", fs=250, output="sos"), x, axis=1); g, h = (np.clip(s(.006, .1), -1.2, 2.5) for _ in range(2))
    if kind == "drowsy": x = x + np.clip(.9 + 1.1 * g, 0, None) * b(4, 8) - .5 * np.clip(g, 0, 1.4) / 1.4 * b(8, 13)
    if kind == "sleep": x = x + np.clip(1.5 + 1.5 * g, 0, None) * b(1, 4) + np.clip(.8 + .9 * h, 0, None) * b(4, 8) - .6 * b(8, 12)
    return x
def make(out, name, stem, sub, kind, seed):
    TR, FS = c7.TR, c7.FS; rng = np.random.default_rng(int(seed)); X, names, pos = c7.read(stem); p0, P, K = c7.clock(pos, len(X)); assert P == TR, "a run without a shared clock cannot be a source"; Y, m0, k = c7.gradient(X, pos); i0 = int(round(p0)); a = i0 - m0 * 20; ix = [names.index(c) for c in c7.SCALP]; y = Y[ix]; n = y.shape[1]
    assert names[:30] == c7.SCALP; dr = y - hp(y, .4); f0, _ = c7.pump_rate(hp(y, .5)); pu = c7.pump(hp(y, .5), f0 * np.arange(n) / 250., W=15.); V = lp(hp(y, .5) - pu, 40.); e = c7.ungate(Y[names.index("ECG")], m0, k); r, q = c7.heartbeats(e, V, m0, m0 + len(pos) * 525); art, info = heart(V, r, e); known = art + pu + dr; x = eeg(sub, kind, n, rng); full = x + known
    info.update(name=name, src=stem, lemon=sub, kind=kind, hr=q["hr"], rms_truth=round(float(x.std(1).mean()), 1), rms_heart=round(float(np.sqrt((art ** 2).mean())), 1), f0=round(f0, 4)); s = np.round(p0 + K * P - c7.PRE).astype(int); Kn = len(K); F = np.fft.rfftfreq(TR, 1 / FS); hi = (F > 100) & (F < 800); G = np.zeros((Kn, Kn)); sd = np.array([X[s[9]:s[9] + TR, c].std() for c in range(30)])
    for c in np.argsort(sd)[::-1][:10]: E = np.stack([np.fft.rfft(X[i:i + TR, c].astype(np.float32))[hi] for i in s]); E -= E[3:-3].mean(0); E[0] = E[-1] = 0; E /= np.sqrt((np.abs(E) ** 2).sum()); G += np.real(E @ E.conj().T)
    H = np.c_[np.ones(Kn), np.linalg.eigh(G)[1][:, ::-1][:, :NG]]; end = min(len(X), a + n * 20); os.makedirs(out, exist_ok=True); W = np.memmap(f"{out}/{name}_eeg.eeg", dtype="<i2", mode="w+", shape=(end - a, 32)); res = []; st = (s - a) / 20.
    for c in range(32):
        if c >= 30: W[:, c] = X[a:end, c]; continue
        q = resample_poly(full[c], 20, 1)[:end - a] + float(np.median(X[i0:i0 + TR * len(pos):50, c])) * .5; src = X[a:end, c].astype(float) * .5 - resample_poly(known[c], 20, 1)[:end - a]; E = np.stack([src[i - a:i - a + TR] for i in s]); E -= E.mean(1, keepdims=True); w = np.linalg.lstsq(H, E, rcond=None)[0]; f = np.fft.rfft(w[1:], axis=1); f[:, np.fft.rfftfreq(TR, 1 / FS) < 8] = 0; w[1:] = np.fft.irfft(f, TR, axis=1); g = H @ w; g0 = np.zeros(end - a); d = g - c7.running(g, c7.NV)
        for j, i in enumerate(s): q[i - a:i - a + TR] += g[j]; g0[i - a:i - a + TR] = d[j]
        W[:, c] = np.clip(np.round(q / .5), -32767, 32767).astype(np.int16); v = c7.band(oaconvolve(np.pad(g0, 600), c7.LP, mode="valid")[::20], 1., 30.); res.append([np.sqrt((v[int(i):int(i) + 525] ** 2).mean()) for i in st])
    W.flush(); res = np.array(res); m = np.median(res / np.median(res, 1, keepdims=True), 0); mv = m > 3; info["moved"] = int(mv.sum()); info["gradient_left"] = round(float(np.median(res)), 1); open(f"{out}/{name}_eeg.vhdr", "w", encoding="utf-8").write(open(c7.RAW + stem + "_eeg.vhdr", encoding="utf-8", errors="replace").read().replace(stem, name))
    open(f"{out}/{name}_eeg.vmrk", "w", encoding="utf-8").write(f"Brain Vision Data Exchange Marker File, Version 1.0\n\n[Common Infos]\nCodepage=UTF-8\nDataFile={name}_eeg.eeg\n\n[Marker Infos]\nMk1=New Segment,,1,1,0,20181010141715625536\n" + "".join(f"Mk{j + 2}=Response,R128,{q - a + 1},1,0\n" for j, q in enumerate(pos)))
    np.savez(f"{out}/{name}_truth.npz", truth=x[:, m0:m0 + len(pos) * 525].astype(np.float32), beats=(r - m0) / 250., moved=mv[K >= 0], names=np.array(c7.SCALP), info=json.dumps(info)); print(json.dumps(info), flush=True)
def logpower(v): return np.log((v[:, :v.shape[1] // 500 * 500].reshape(len(v), -1, 500) ** 2).mean(2) + 1e-6)
def score(Y, t, ends=0):
    """Y: cleaned, 30 x n, uV, from the first trigger on; t: truth file. Per band: correlation of the 2 s log power course with the truth (30 channels), error power / true power. `ends`: windows left out at both ends."""
    T = hp(t["truth"].astype(float), .5); n = min(T.shape[1], Y.shape[1]); T, Y = T[:, :n], Y[:, :n]; mv = np.repeat(t["moved"], 525)[:n // 500 * 500]; g = ~mv[:len(mv) // 500 * 500].reshape(-1, 500).any(1)
    if ends: g[:ends] = False; g[-ends:] = False
    o = {}; w = np.repeat(g, 500); m = len(w); cc = lambda a, b: (lambda a, b: (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12))(a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True))
    for b, f in BANDS.items(): p, q = (sosfiltfilt(butter(4, f, "band", fs=250, output="sos"), v, axis=-1) for v in (T, Y)); o[b] = cc(logpower(p)[:, g], logpower(q)[:, g]), ((q - p)[:, :m][:, w] ** 2).mean(1) / (p[:, :m][:, w] ** 2).mean(1)
    return o
def line(o): return " ".join(f"{b} {np.median(r):.2f}/{r.min():.2f} err {np.median(e):.2f}" for b, (r, e) in o.items()) + " | mean %.3f worst channel %.3f" % (np.mean([np.median(r) for r, _ in o.values()]), np.mean([r.min() for r, _ in o.values()]))
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "make": make(*sys.argv[2:8])
    if sys.argv[1] == "score": t = np.load(f"{sys.argv[3]}/{sys.argv[2]}_truth.npz"); Y = np.load(sys.argv[4])["eeg"] * 1e6; print(sys.argv[2], line(score(Y, t)), "| 10 s off at both ends:", line(score(Y, t, 5)))
