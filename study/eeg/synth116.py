"""Recordings with a known EEG, to test clean116.py from the scanner's raw file on.

 raw file = known EEG         a person recorded outside the scanner (LEMON, as in synth768.py), turned into the 43 electrode pairs; TP7 and TP8 stand for the mastoids. alert: eyes open; drowsy and sleep: eyes closed, with theta or
                              delta in bouts and fading alpha
      + heartbeat artifact    of a real run, by the model of synth768.py, which shares nothing with the removal; beats from the audit's table, not from the finder of clean768.py
      + gradient artifact     of that run: mean volume plus 10 patterns of change over the volumes, their time courses taken above 100 Hz, where there is no EEG
      + pump, fixed lines, drift below 0.4 Hz and the six other channels as recorded in that run
 then the authors' own step, rebuilt from their raw and cleaned files: minus the mean volume, median of 10 samples, zero-phase filter (gain in authors_gain.npz).

  python synth116.py make OUTDIR NAME SOURCE_RUN LEMON_SUB alert|drowsy|sleep SEED     writes NAME.npz: x (43 pairs, 250 Hz, uV, from the rebuilt authors' file), raw250 (the same from the raw file with a running template),
                                                                                       other (channels 44 to 49), truth (43 pairs), truth_el (34 electrodes), beats, moved, info"""
import sys, os, json, warnings
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly
from scipy.ndimage import median_filter
import clean768 as c7, clean116 as c1, synth768 as s7
from clean116 import N, B, SCALP
LEMON = os.environ.get("LEMON", "/data/audit/eeg768/lemon/"); GAIN = os.environ.get("GAIN116", "/data/eeg116/authors_gain.npz"); BEATS = os.environ.get("BEATS116", "/data/audit/ds116/handover/beats_final/"); NG = 10; BANDS = s7.BANDS
hp = lambda x, f: sosfiltfilt(butter(2, f, "high", fs=250, output="sos"), x, axis=-1); lp = lambda x, f: sosfiltfilt(butter(4, f, fs=250, output="sos"), x, axis=-1)
def raw_file(run):
    import scipy.io as sio
    f = lambda k: next(v for q, v in sio.loadmat(f"{c1.RAW}{run}_{k}.mat").items() if not q.startswith("__")).astype(float); return f("EEG_raw") * 100., f("EEG_noGA")
def eeg36(sub, kind, n, rng):
    """36 x n potentials in uV (one common reference; it drops out in the pairs)."""
    import mne; q = [{"LM": "TP7", "RM": "TP8"}.get(k, k) for k in N]; r = mne.io.read_raw_eeglab(f"{LEMON}sub-{sub}_{'EO' if kind == 'alert' else 'EC'}.set", preload=True, verbose="ERROR"); miss = [k for k in q if k not in r.ch_names]
    if miss: r = mne.io.RawArray(np.vstack([r.get_data(), np.zeros((len(miss), r.n_times))]), mne.create_info(r.ch_names + miss, 250., "eeg"), verbose="ERROR"); r.set_montage("standard_1005", verbose="ERROR"); r.info["bads"] = miss; r.interpolate_bads(verbose="ERROR")
    x = r.get_data(picks=q) * 1e6; assert x.shape[1] >= n; x = np.clip(x[:, :n], -250, 250); s = lambda lo, hi: (lambda v: v / v.std())(sosfiltfilt(butter(2, [lo, hi], "band", fs=250, output="sos"), rng.normal(size=n))); b = lambda lo, hi: sosfiltfilt(butter(3, [lo, hi], "band", fs=250, output="sos"), x, axis=1); g, h = (np.clip(s(.006, .1), -1.2, 2.5) for _ in range(2))
    if kind == "drowsy": x = x + np.clip(.9 + 1.1 * g, 0, None) * b(4, 8) - .5 * np.clip(g, 0, 1.4) / 1.4 * b(8, 13)
    if kind == "sleep": x = x + np.clip(1.5 + 1.5 * g, 0, None) * b(1, 4) + np.clip(.8 + .9 * h, 0, None) * b(4, 8) - .6 * b(8, 12)
    return x
def authors(X):
    """Their gradient step on 1000 Hz data in uV (channels x 340000)."""
    z = np.load(GAIN); E = X.reshape(len(X), 170, 2000); X = median_filter((E - E.mean(1, keepdims=True)).reshape(len(X), -1), (1, 10)); n = X.shape[1]; P = np.pad(X, ((0, 0), (4000, 4000))); return np.fft.irfft(np.fft.rfft(P, axis=1) * np.interp(np.fft.rfftfreq(n + 8000, 1e-3), z["f"], z["H"]), n + 8000, axis=1)[:, 4000:-4000]
up = lambda x: resample_poly(np.pad(x, ((0, 0), (50, 50)), mode="edge"), 4, 1, axis=1)[:, 200:-200]
def fixed_lines(Y, top=12, w=15000):
    """Narrow lines that are neither locked to the volume nor to the pump (29.3, 39.2 Hz and others), each with amplitude and phase averaged over 60 s."""
    n = Y.shape[1]; m = 1 << 17; S = np.abs(np.fft.rfft(Y * np.hanning(n), m, axis=1)) ** 2; f = np.fft.rfftfreq(m, .004); g = np.arange(0, len(f), 32); md = np.array([np.median(S[:, max(0, i - 262):i + 263], 1) for i in g]).T; r = np.median(S / np.stack([np.interp(np.arange(len(f)), g, v) for v in md]), 0); r[(f < 13) | (f > 46) | (np.abs(f - np.round(f * 2) / 2) < .03) | (np.abs(f - np.round(f / 2.4) * 2.4) < .05)] = 0; out = np.zeros_like(Y); hz = []; t = np.arange(n) / 250.; h = np.hanning(w + 1); den = np.convolve(np.ones(n), h, "same")
    for _ in range(top):
        i = int(r.argmax())
        if r[i] < 12: break
        e = np.exp(-2j * np.pi * f[i] * t); out += 2 * np.real(np.stack([np.fft.ifft(np.fft.fft(y * e, 2 * n) * np.fft.fft(h, 2 * n))[w // 2:w // 2 + n] for y in Y]) / den * np.conj(e)); hz.append(round(float(f[i]), 2)); r[np.abs(f - f[i]) < .06] = 0
    return out, hz
def beats_model(V, b, ecg, P=1500):
    """synth768.heart leaves out beats close to the ends of the signal. A real run starts and stops in the middle of the heart's rhythm, so 6 s are added on both sides, borrowed from the run itself: what lies before its tenth beat, and what lies after its tenth beat from the end, joined beat on beat."""
    n = V.shape[1]; d = np.diff(b); J = [i for i in range(9, 21) if b[i] - b[0] >= P]; K = [i for i in range(len(b) - 10, len(b) - 20, -1) if b[-1] - b[i] >= P]                 # places with a similar interval, at least P samples in
    j = min(J, key=lambda i: abs(d[i - 1] - d[0])); k = min(K, key=lambda i: abs(d[i - 1] - d[-1])); a, z = int(round(b[j] - b[0])), int(round(b[-1] - b[k])); i0, i1 = np.arange(-P, 0) + a, np.arange(n, n + P) - z
    join = lambda x: np.concatenate([x[..., i0], x, x[..., i1]], -1); e = np.r_[b[(b - a >= -P) & (b < b[j] - 1)] - a, b, b[(b > b[k] + 1) & (b + z < n + P)] + z]; A, info = s7.heart(join(V), np.sort(e) + P, join(ecg)); return A[:, P:P + n], info
def flat_ends(X):
    """The raw file itself jumps in its last 10 to 20 ms (by 100 to 200 uV against the mean volume). Bridged here, or the filters below would smear it over the last second."""
    m = np.tile(X.reshape(len(X), 170, 2000).mean(1), 170); return m + c1.ends(X - m)
def make(out, name, run, sub, kind, seed):
    rng = np.random.default_rng(int(seed)); s = int(run[3:5]); R, G0 = raw_file(run); X = flat_ends(R[:43]); G0[:47] = c1.ends(G0[:47]); n = 85000; use = [i for i in range(43) if i + 1 not in c1.LEFT_OUT[s]]; bt = np.load(f"{BEATS}{run}.npz")["r_s"] * 250.
    y = c1.down(X); y = y - c1.volume_mean(y); y = y - y.mean(1, keepdims=True); dr = y - hp(y, .4); H = hp(y, .5); f0, pk = c1.pump_rate(H[use]); pu = c7.pump(H, f0 * np.arange(n) / 250., W=15.) if pk > 4 else 0 * H; ln, hz = fixed_lines(H - pu); V = lp(H - pu - ln, 40.); w = np.zeros((43, 30)); w[use] = np.linalg.svd(V[use], full_matrices=False)[0][:, :30]      # synth768.heart is written for 30 channels: the 30 strongest components of the pairs
    ld = c1.down(G0[45:47]); ld = hp(ld - c1.volume_mean(ld), 1.); L = {1: 1, 2: 0, 3: 0, 4: 1, 5: 1, 6: 0, 7: 0, 8: 0, 9: 1, 10: 1, 11: 1, 12: 0, 13: 0, 14: 1, 15: 0, 16: 1, 17: 1}[s]; a30, info = beats_model(w.T @ V, bt, ld[L]); art = w @ a30; known = art + pu + ln + dr; x = B @ eeg36(sub, kind, n, rng)
    E = X.reshape(43, 170, 2000); sd = E.std((1, 2)); F = np.fft.rfftfreq(2000, 1e-3); hi = (F > 105) & (F < 450); Gm = np.zeros((170, 170))
    for c in np.argsort(sd)[::-1][:10]: Q = np.fft.rfft(E[c], axis=1)[:, hi]; Q = Q - Q[3:-3].mean(0); Q[0] = Q[-1] = 0; Q /= np.sqrt((np.abs(Q) ** 2).sum()); Gm += np.real(Q @ Q.conj().T)
    H2 = np.c_[np.ones(170), np.linalg.eigh(Gm)[1][:, ::-1][:, :NG]]; src = (X - X.mean(1, keepdims=True) - up(known)).reshape(43, 170, 2000); src = src - src.mean(2, keepdims=True); g = np.zeros_like(src)
    for c in range(43): W = np.linalg.lstsq(H2, src[c], rcond=None)[0]; f = np.fft.rfft(W[1:], axis=1); f[:, F < 8] = 0; W[1:] = np.fft.irfft(f, 2000, axis=1); g[c] = H2 @ W
    full = up(x + known) + g.reshape(43, -1) + X.mean(1, keepdims=True); d = c1.down((g - np.stack([c7.running(q, c7.NV) for q in g])).reshape(43, -1)); v = np.sqrt((c7.band(d, 1., 30.).reshape(43, 170, 500) ** 2).mean(2)); mv = np.median(v / np.median(v, 1, keepdims=True), 0) > 3
    W = c1.matrix(c1.LEFT_OUT[s])[0][:34]; te = hp(W @ x, .5); r250 = c1.down(full); info.update(name=name, src=run, lemon=sub, kind=kind, rms_truth=round(float(te.std(1).mean()), 1), rms_heart=round(float((W @ art).std(1).mean()), 1), rms_heart_real=round(float((W @ V).std(1).mean()), 1), pump=round(pk, 1), lines=hz, gradient_left=round(float(np.median(v)), 2), moved=int(mv.sum())); os.makedirs(out, exist_ok=True)
    np.savez(f"{out}/{name}.npz", x=c1.down(authors(full)).astype(np.float32), raw250=r250.astype(np.float32), other=c1.down(G0[43:49]).astype(np.float32), truth=x.astype(np.float32), truth_el=te.astype(np.float32), beats=bt, moved=mv, sub=s, info=json.dumps(info)); print(json.dumps(info), flush=True)
def logpower(v): return np.log((v[:, :v.shape[1] // 500 * 500].reshape(len(v), -1, 500) ** 2).mean(2) + 1e-6)
def score(Y, t, ends=0, skip=()):
    """Y: 34 x n, uV. Per band: correlation of the 2 s log power course with the truth for every electrode, error power / true power. ends: windows left out at both ends; skip: electrodes left out."""
    T = t["truth_el"].astype(float); g = ~t["moved"].copy(); k = [i for i in range(34) if SCALP[i] not in skip]
    if ends: g[:ends] = False; g[-ends:] = False
    o = {}; w = np.repeat(g, 500); cc = lambda a, b: (lambda a, b: (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12))(a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True))
    for b, f in BANDS.items(): p, q = (sosfiltfilt(butter(4, f, "band", fs=250, output="sos"), v[k], axis=-1) for v in (T, Y)); o[b] = cc(logpower(p)[:, g], logpower(q)[:, g]), ((q - p)[:, w] ** 2).mean(1) / (p[:, w] ** 2).mean(1)
    return o
line = s7.line
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "make": make(*sys.argv[2:8])
