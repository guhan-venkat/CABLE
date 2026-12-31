"""EEG of ds000116 (auditory and visual oddball during fMRI, 17 people, 6 runs each): the authors' gradient-cleaned files -> cleaned EEG at 250 Hz.  EEG only, no fMRI is read.

Input: EEG_noGA.mat of the public release 1.0.0, 49 rows at 1 kHz in uV: 43 pairs of electrodes, two eye channels (44, 45), two heart leads (46, 47), stimuli (48), answers (49). 170 volumes of 2 s = 2000 samples; sample 0 is the
start of volume 0. The authors subtracted the mean volume, took the median of 10 samples and filtered without delay (gain, measured against their raw files: .47 at 1 Hz, .94 at 2 Hz, 1 from 3 to 30 Hz, .97 at 45 Hz, 0 at 60 Hz).
To start from the raw files instead is worse on recordings with known EEG, so their step stays.

Steps. The recipe of clean768.py (ds003768; sources there); what is different here is marked *
 1 ends *              the authors' filter left a spike in the last 20 ms of every run and a jump in the first 3 ms: bridged.
 2 250 Hz, volumes     low-pass flat to 70 Hz; running mean of 31 volumes, which takes out the lines at multiples of 0.5 Hz that the authors' single mean volume left (strongest at 32 Hz); 0.5 Hz high-pass. No notches.
 3 electrodes *        43 pairs -> 34 electrodes minus the mean mastoid, by least squares. The authors' bad pairs are left out. Pairs 34 to 37 stand in the order that the recordings show, not in the printed one (audit/ds000116_audit.md).
                       Persons 8 (P8, PO8) and 16 (FC6, T8, CP6, P8, right mastoid) have electrodes that are cut off by missing pairs: they get the offset that makes the voltage map smoothest.
 4 cold-head pump      lines at multiples of 2.4 Hz, following the pump's rate.
 5 heartbeats          clean768.heartbeats, from lead 46 or 47 and the EEG together. The channel used before (44) is an eye channel.
                       * Started again in every minute, for hearts that change their rate. * The beats next to the two ends are decided again (end_beats()): the run starts and stops with the scan, and the finder was made for longer recordings.
 6 heartbeat artifact  clean768.heart: running mean of 31 beats, then the components that are at least 3 times stronger in beats than at random times. * Beats just outside the scan are guessed from the last interval.
 7 three rounds        heartbeat, pump and movement leak into the volume template; their running mean is given back and steps 4 to 6 are done again.
 8 bad electrodes      unlike the prediction from the others in more than 40% of the 5 s windows (PREP); rebuilt by spherical splines.

Second version of the files (command `loops`), more than the common recipe:
 9 loops *             Voltages of the brain add up to zero around a closed loop of pairs. What does not (3 to 7 signals, depending on the person) is artifact: head movement in the field, heartbeats, vibration. These signals serve as sensors, as the wire loops of
                       Masterton et al. 2007 and van der Meer et al. 2016: the electrodes are regressed on them (up to 96 ms to both sides, windows of 60 s) before step 4 and once more at the end. The beats are those of the first version.
                       Pairs whose gains differ a little let EEG into the loops, and the regression would then take it out of the electrodes. A guard prevents that (told()); its size was chosen for gains that are right and for gains that are 5% off.
The template uses volumes before and after, and the filters are zero-phase: this is cleaning of a whole recording, not a causal step.

Limits. Known EEG added to real runs comes back at .8 to .9 of its size: means over 31 volumes and 31 beats and the fitted components take a little of everything. The first volume keeps more artifact than the others. Person 16 has no working right
mastoid: the reference, and with it every electrode, rests on the guess of step 3. Persons 2 and 6 have weak beats in some runs. The loops show artifact in the first version that neither heartbeat, pump nor template explain (loop_share in the logs).

Every choice was made on six recordings with known EEG (synth116.py), never on fMRI; the scores on eleven others, and all numbers of the real runs before and after, are in clean116_results.jsonl.

  python clean116.py fetch PROCS RUN...               public files to $RAW116 or /data/eeg116/mat/ ; RUN like sub01-scan01 (scans 1 to 3 auditory, 4 to 6 visual)
  python clean116.py run   OUTDIR PROCS RUN...        common recipe: OUTDIR/sub01-scan01.npz and OUTDIR/log/sub01-scan01.json
  python clean116.py loops OUTDIR PROCS RUN...        second version, with step 9
  python clean116.py list  OUTDIR                     table of all logs, and the runs that are still bad (rule: verdict())
Output: eeg (34 x 85000, volts), ecg (the heart lead, volts), stim (row 48), sfreq 250, channels, trig (s, start of every volume), rpeaks (s, R waves), bad (rebuilt electrodes), n_beats, hr (beats a minute).
"""
import sys, os, re, json, glob, time, warnings
import numpy as np
from scipy.signal import firwin, oaconvolve
import clean768 as c7
from clean768 import fs, hp, band
RAW = os.environ.get("RAW116", "/data/eeg116/mat/"); NVOL, TR = 170, 500                                            # volumes, samples of one volume at 250 Hz
SCALP = "Fp1 Fp2 AF3 AF4 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 CP5 CP1 CP2 CP6 P7 P3 Pz P4 P8 PO7 PO3 PO4 PO8 O1 Oz O2".split(); N = SCALP + ["LM", "RM"]
PAIRS = ("C3-T7 T7-LM LM-CP5 CP5-P7 P7-PO7 PO7-PO3 PO3-O1 O1-Oz PO3-P3 P3-CP1 Pz-CP1 CP1-C3 Cz-C3 Fp2-Fp1 Fp1-AF3 AF4-Fp2 AF3-F3 F4-AF4 F3-F7 F8-F4 FC1-F3 F4-FC2 F7-FC5 FC6-F8 FC5-T7 T8-FC6 Cz-Fz Fz-FC1 FC2-Fz T8-C4 RM-T8 CP6-RM P8-CP6 "
         "Oz-O2 O2-PO4 PO4-PO8 PO8-P8 P4-PO4 CP2-P4 CP2-Pz CP2-C4 C4-Cz Pz-Oz").split()
LEFT_OUT = {1: [8, 24], 2: [5, 30], 3: [29, 30, 34, 36], 4: [23, 24, 30], 5: [8, 30], 6: [9, 24, 30], 7: [30], 8: [28, 29, 30, 33, 36], 9: [29, 30, 33], 10: [24, 29, 33], 11: [16, 24, 30], 12: [30], 13: [30], 14: [30], 15: [8, 16, 28, 34, 37], 16: [16, 24, 28, 30, 37], 17: [7, 33]}


# ---------------------------------------------------------------------------------------------------------------- electrode pairs -> electrodes
def positions(names):
    import mne
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); P = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    P = {**P, "LM": P["M1"] if "M1" in P else P["TP9"], "RM": P["M2"] if "M2" in P else P["TP10"]}; return np.array([P[n] for n in names])
def spline_weights():
    """36 x 36: every electrode predicted from the 35 others by spherical splines."""
    from mne.bem import _fit_sphere
    from mne.channels.interpolation import _make_interpolation_matrix as mat
    X = positions(N); X = X - _fit_sphere(X)[1]; S = np.zeros((36, 36))
    for i in range(36): o = np.arange(36) != i; S[i, o] = mat(X[o], X[[i]])[0]
    return S
B = np.zeros((43, 36))
for _i, _p in enumerate(PAIRS): B[_i, N.index(_p.split("-")[0])], B[_i, N.index(_p.split("-")[1])] = 1, -1
SMOOTH, PUMP, ENDS = None, 5., 2                                                                                              # PUMP: height of the pump's lines over their surroundings from which on they are taken out. ENDS: beats close to the ends decided again (0 no, 1 start, 2 both)
def matrix(bad):
    """36 x 43: pairs (numbers in `bad`, from 1, left out) -> electrodes and mastoids, minus the mean mastoid. Least squares. A group of electrodes that is cut off by missing pairs gets the offset that makes the map smoothest. Also: is anything cut off?"""
    global SMOOTH
    g = np.array([i + 1 not in bad for i in range(43)]); s, Vt = np.linalg.svd(B[g])[1:]; rk = int((s > 1e-6).sum()); W = np.zeros((36, 43)); W[:, g] = np.linalg.pinv(B[g], rcond=1e-6); F = Vt[rk:].T; F = F - F.mean(0); u, z, _ = np.linalg.svd(F, full_matrices=False); F = u[:, z > 1e-6]
    if F.shape[1]:
        if SMOOTH is None: SMOOTH = np.eye(36) - spline_weights()
        W = W - F @ np.linalg.pinv(SMOOTH @ F) @ SMOOTH @ W
    return W - .5 * (W[34] + W[35]), F.shape[1]


# ---------------------------------------------------------------------------------------------------------------- file, volume template, pump
LP = firwin(241, 85., window=("kaiser", 9.), fs=1000)                                                                # flat to 70 Hz, -90 dB from 100 Hz, as for ds003768
def down(x): return oaconvolve(np.pad(x, ((0, 0), (120, 120)), mode="edge"), LP[None], mode="valid", axes=1)[:, ::4]
def ends(G, a=3, b=20):
    """The authors' filter left a spike in the last 20 ms of every run (up to 20 times the usual size) and a jump in the first 3 ms: both are bridged by the value next to them."""
    G = G.copy(); G[:, :a] = G[:, [a]]; G[:, -b:] = G[:, [-b - 1]]; return G
def fetch(run):
    """One gradient-cleaned file of the public dataset (release 1.0.0) to $RAW116; size and MD5 against the server's."""
    import urllib.request as u, hashlib
    k = int(run[10:12]) - 1; url = f"https://s3.amazonaws.com/openneuro/ds000116/ds000116_R1.0.0/uncompressed/sub{int(run[3:5]):03d}/EEG/task{k // 3 + 1:03d}_run{k % 3 + 1:03d}/EEG_noGA.mat"; f = f"{RAW}{run}_EEG_noGA.mat"; h = u.urlopen(u.Request(url, method="HEAD"), timeout=60).headers; n, tag = int(h["Content-Length"]), h["ETag"].strip('"'); os.makedirs(RAW, exist_ok=True)
    if not (os.path.exists(f) and os.path.getsize(f) == n): u.urlretrieve(url, f + ".part"); os.replace(f + ".part", f)
    d = hashlib.md5(open(f, "rb").read()).hexdigest(); return json.dumps(dict(run=run, bytes=os.path.getsize(f), size_right=os.path.getsize(f) == n, md5=d, md5_right=None if "-" in tag else d == tag))
def read(run, raw=None):
    """43 pairs, 4 other channels (two for the eyes, two heart leads) at 250 Hz in uV, stimulus channel. Sample 0 = start of volume 0."""
    import scipy.io as sio
    G = next(v for k, v in sio.loadmat(f"{raw or RAW}{run}_EEG_noGA.mat").items() if not k.startswith("__")).astype(float); assert G.shape == (49, NVOL * TR * 4), G.shape; Y = down(ends(G[:47])); return Y[:43], Y[43:47], G[47, ::4]
def volume_mean(x, w=c7.NV):
    """What the running mean of 31 volumes takes out of x (channels x time)."""
    E = x.reshape(len(x), -1, TR); lo, hi = c7.windows(E.shape[1], w); c = np.cumsum(np.concatenate([np.zeros((len(x), 1, TR)), E], 1), 1); return ((c[:, hi] - c[:, lo]) / (hi - lo)[None, :, None]).reshape(len(x), -1)
def pump_rate(Y, nf=1 << 18):
    """Rate of the cold-head pump and the height of its lines over their surroundings, from the multiples 14 to 31 of 2.4 Hz (without those of 12 Hz, which fall on multiples of 1 / TR)."""
    S = np.abs(np.fft.rfft((Y - Y.mean(1, keepdims=True)) * np.hanning(Y.shape[1]), nf, axis=1)) ** 2; f0 = np.arange(2.3965, 2.4036, .0001); v = np.zeros(len(f0)); ks = [k for k in range(14, 32) if k % 5]
    for k in ks: i0, i1 = int((k * 2.4 - .8) / fs * nf), int((k * 2.4 + .8) / fs * nf); s = np.median(S[:, i0:i1] / np.median(S[:, i0:i1], axis=1, keepdims=True), 0); v += np.log(s[np.round(k * f0 / fs * nf).astype(int) - i0])
    return float(f0[v.argmax()]), float(np.exp(v.max() / len(ks)))

def pump_turns(Y, f0, w=50000, hop=12500):
    """Turns of the pump at every sample: its rate in windows of 200 s, every 50 s; windows without clear lines take the rate of their neighbours (as in clean768.py)."""
    n = Y.shape[1]; s = np.arange(0, max(n - w, 0) + 1, hop); q = np.array([pump_rate(Y[:, i:i + w], 1 << 17) for i in s]); ok = q[:, 1] > PUMP; return np.cumsum(np.interp(np.arange(n), s[ok] + w / 2, q[ok, 0]) if ok.any() else np.full(n, f0)) / fs


# ---------------------------------------------------------------------------------------------------------------- heartbeat
def fit(V, r, a, b, m=20):
    """Share of the power of V (channels x time, 1 to 15 Hz) between a and b that the mean of the m nearest OTHER beats predicts. Below zero for beats at random times. Only beats between a and b are used."""
    q = r[(r >= a) & (r < b)] + .21 * fs
    if len(q) < m + 2: return -1.
    H = int(round(.6 * np.median(np.diff(q)))); q = q[(q > H + 2) & (q < V.shape[1] - H - 3)]; tau = np.arange(-H, H + 1); E = c7.flat(c7.cut(V, q, tau)); u = c7.loud(E); E, q = E[:, u], q[u]; K = len(q)
    if K < m + 2: return -1.
    cs = np.cumsum(np.concatenate([np.zeros((len(E), 1, E.shape[2])), E], 1), 1); lo, hi = c7.windows(K, m + 1); M = (cs[:, hi] - cs[:, lo] - E) / m; e = np.r_[q[0] - H, (q[1:] + q[:-1]) / 2, q[-1] + H]; w = np.stack([(tau >= e[k] - q[k]) & (tau < e[k + 1] - q[k]) for k in range(K)]); return float(1 - (((E - M) ** 2) * w).sum() / ((E ** 2) * w).sum())
def alone(ecg, Y, a, b):
    """Beats from the heart lead alone and from the EEG alone (its strongest 2 to 12 Hz component), as in clean768.heartbeats."""
    Z = band(Y, 2., 12.); s = np.median(np.abs(Z[:, a:b]), 1)[:, None]; Z = np.clip(Z, -8 * s, 8 * s); v = np.linalg.eigh(np.cov(Z[:, a:b]))[1][:, -1] @ Z; return c7.beats1(ecg, a, b, 1., 30.)[0], c7.beats1(v, a, b, 1., 15.)[0]
def agree(u, r, a, b, tol=25):
    """Share of the beats r between a and b that have a beat of u within 100 ms, at the best constant delay. clean768.heartbeats looks for that delay between -0.4 and +0.6 s only: too narrow for a heart that beats every 1.3 s (sub01)."""
    r = r[(r >= a) & (r < b)]; T = np.median(np.diff(r)); return max(float(np.mean(np.min(np.abs(r[:, None] + d - u[None]), 1) <= tol)) for d in np.arange(-T / 2, T / 2 + 5, 5))
def end_beats(ecg, Y, r, inside=190, spread=.12):
    """clean768's finder expects a recording that goes on before and after the scan. Close to the ends its correlation is made of zeros, and it often misplaced the first beat. Beats at least .75 s inside stay. From the first (last) of them outwards the next beat is put where the
    mean of 30 beats, set at that place, leaves the least of electrodes and heart lead unexplained up to the end of the scan. Errors in units of the channel's usual misfit; the electrodes together count as five channels, a second as 28 independent values; prior: interval = usual one, spread 12%.
    A beat whose best place is more than .3 s outside is left to heart()."""
    n = Y.shape[1]; V = np.vstack([band(Y, 1., 15.), band(ecg[None], 1., 30.)]); out = np.asarray(r, float); C = .21 * fs                 # the artifact is centred 210 ms after the R wave
    for side in (0, 1):
        if ENDS < side + 1: break
        X = V if side == 0 else V[:, ::-1]; q = out + C if side == 0 else (n - 1 - out - C)[::-1]; lead = (lambda v: v - C) if side == 0 else (lambda v: n - 1 - v - C); edge = np.array([inside <= lead(v) if side == 0 else lead(v) <= n - 1 - inside for v in q]); k = int(edge.argmax()); ref = q[k:k + 30]
        if len(ref) < 20: continue
        T = float(np.median(np.diff(ref[:12]))); H = int(.75 * T); a = np.round(ref[1:]).astype(int); E = X[:, a[:, None] + np.arange(-H, H + 1)]; M = E.mean(1); mid = np.abs(np.arange(-H, H + 1)) <= T / 2; sd = np.sqrt(np.median(((E - M[:, None]) ** 2)[:, :, mid].mean(2), 1)) + 1e-9; M, Z = M / sd[:, None], X / sd[:, None]; g = np.r_[np.full(len(Y), 5. / len(Y)), 1.]
        def cost(b, m):
            """beats b (centres, rising), up to sample m"""
            t = np.arange(m); w = np.abs(t[None] - b[:, None]).argmin(0); u = np.round(t - b[w]).astype(int); ok = np.abs(u) <= H; D = Z[:, :m].copy(); D[:, ok] -= M[:, u[ok] + H]; return .5 * (g[:, None] * np.clip(D, -4, 4) ** 2).sum() * 28 / fs
        q = q[k:]
        while True:
            m = int(q[0]); r0 = q[0] - (C if side == 0 else -C); d = np.arange(int(.55 * T), int(1.75 * T), 2)                                   # r0: R wave of the outermost beat so far, counted from this end; d: how far outwards the next one lies
            J = [cost(np.r_[q[0] - v - T, q[0] - v, q[0], q[1]], m) + .5 * (np.log(v / T) / spread) ** 2 for v in d]; v = d[int(np.argmin(J))]
            if r0 - v < -75: break
            q = np.r_[q[0] - v, q]
        out = q - C if side == 0 else (n - 1 - q - C)[::-1]
    return out
def heartbeats(ecg, Y, L=15000, better=.03):
    """clean768.heartbeats starts from one usual interval for the whole run. Where the rate changes a lot (sub06-scan01: 105 beats a minute in the first minute, 66 later) it can settle on a wrong rate. So it is started again from every minute alone,
    and the beats of a minute are exchanged when the new ones, at another rate, predict the EEG of that minute clearly better."""
    n = Y.shape[1]; r, info = c7.heartbeats(ecg, Y, 0, n); V = band(Y, 1., 15.); info["restarted"] = []; cuts = {0, n}
    for a in range(0, n - L + 1, L):
        b = n if a + 2 * L > n else a + L; q = c7.heartbeats(ecg, Y, a, b)[0]; k0, k1 = ((v >= a) & (v < b) for v in (r, q))
        if abs(k0.sum() - k1.sum()) < 3 or fit(V, q, a, b) < fit(V, r, a, b) + better: continue
        new = np.r_[r[r < a], q[k1], r[r >= b]]; d = np.diff(new); T = np.median(np.diff(q[k1])); drop = [i + 1 for i in np.flatnonzero(d < .6 * T)]; r = np.delete(new, drop); info["restarted"].append(int(a / fs)); cuts |= {a, b}
    if ENDS: r = end_beats(ecg, Y, r)
    w = []; e = sorted(cuts)                                                                                             # the checks, stretch by stretch, weighted by the number of beats
    for a, b in zip(e[:-1], e[1:]): i = c7.heartbeats(ecg, Y, a, b)[1] if len(e) > 2 else info; w.append([((r >= a) & (r < b)).sum(), i["weak"], i["corr_ecg"], i["corr_eeg"], i["short"], i["long"], *(agree(u, r, a, b) for u in alone(ecg, Y, a, b))])
    w = np.array(w, float); m = [float(v) for v in np.average(w, axis=0, weights=w[:, 0])]; info.update(n_beats=int(((r >= 0) & (r < n)).sum()), hr=round(60 * fs / float(np.median(np.diff(r))), 1), weak=round(m[1], 3), corr_ecg=round(m[2], 2), corr_eeg=round(m[3], 2), short=int(w[:, 4].sum()), long=int(w[:, 5].sum()), lead_agrees=round(m[6], 3), eeg_agrees=round(m[7], 3), both=round(min(m[6:]), 3)); return r, info
def heart(Y, r, ratio=3., pad=750, outside=True):
    """clean768.heart for a recording that starts and stops with the scan. Beats just outside are guessed from the last interval, and the signal is continued there with the mean beat; means and basis come from whole beats inside."""
    if not outside: return c7.heart(Y, r, 0, Y.shape[1], ratio)
    n = Y.shape[1]; d0, d1 = np.median(np.diff(r[:6])), np.median(np.diff(r[-6:])); rr = np.median(np.diff(r)); H = .75 * rr + 4
    q = np.r_[(r[0] - d0 * np.arange(1, 9))[::-1], r, r[-1] + d1 * np.arange(1, 9)]; q = q[(q > -pad + H - .21 * fs) & (q < n + pad - H - .21 * fs)] + pad; a, b = pad + H - .0, pad + n - H
    Z = np.pad(Y, ((0, 0), (pad, pad))); m, _ = c7.heart(Z, q, a, b, 0)
    if ratio: Z[:, :pad], Z[:, pad + n:] = m[:, :pad], m[:, pad + n:]; m, k = c7.heart(Z, q, a, b, ratio)
    else: k = 0
    return m[:, pad:pad + n], k
def moved(C):
    """C where a volume is more than 3 times louder (1 to 30 Hz) than the channel's median volume, zero elsewhere; and the share of such volumes."""
    v = band(C, 1., 30.).reshape(len(C), -1, TR); r = np.sqrt((v ** 2).mean(2)); r = r / (np.median(r, 1, keepdims=True) + 1e-9); return np.where((r > 3)[:, :, None], C.reshape(len(C), -1, TR), 0).reshape(len(C), -1), float((np.median(r, 0) > 3).mean())


# ---------------------------------------------------------------------------------------------------------------- bad electrodes
def stats(E, good, a=0, b=None):
    """E: 36 x n (electrodes and mastoids). Loudness (1 to 30 Hz) over the median, over the prediction from the good others (spherical splines), median correlation with it, share of 5 s windows in which it is below .75."""
    v = band(E, 1., 30.)[:, a:b]; p = predict(v, good); n = v.shape[1] // 1250 * 1250; w = lambda x: x[:34, :n].reshape(34, -1, 1250); u, q = (x - x.mean(2, keepdims=True) for x in (w(v), w(p))); su, sq = np.sqrt((u ** 2).mean(2)), np.sqrt((q ** 2).mean(2)); r = (u * q).mean(2) / (su * sq + 1e-9); s = np.median(su, 1)
    return s / np.median(s[good]), np.median(su / (sq + 1e-9), 1), np.median(r, 1), (r < c7.CORR).mean(1)
XYZ = None
def predict(E, good, idx=None):
    """Every electrode (or those in idx) from the other good ones and both mastoids."""
    global XYZ
    from mne.channels.interpolation import _make_interpolation_matrix as mat
    if XYZ is None: from mne.bem import _fit_sphere; X = positions(N); XYZ = X - _fit_sphere(X)[1]
    g = np.r_[np.flatnonzero(good), 34, 35]; o = np.zeros((34 if idx is None else len(idx), E.shape[1]))
    for j, i in enumerate(range(34) if idx is None else idx): k = np.setdiff1d(g, [i]); o[j] = mat(XYZ[k], XYZ[[i]])[0] @ E[k]
    return o
def bad_electrodes(E, good):
    good = good.copy(); why = {}
    while True:
        *o, f = stats(E, good); g = np.where(good, f - 1e-3 * o[2], -1); i = int(g.argmax())
        if f[i] <= c7.SHARE or good.sum() < 18: return why, *o, f
        why[SCALP[i]] = "unlike"; good[i] = False


# ---------------------------------------------------------------------------------------------------------------- loops of pairs as sensors of artifact
LAGS, WIN, GUARD = tuple(range(-24, 25, 4)), 60, .4                                                                               # neighbours in time: up to 96 ms to both sides; windows in s; guard, see told()
def free_loops(bad):
    """Rows that give what does not fit any set of electrode voltages (pairs in `bad` left out): one signal per free loop. Voltages of the brain add up to zero around a loop, so only artifact and noise of the pairs is left there."""
    g = [i for i in range(43) if i + 1 not in bad]; u, z, _ = np.linalg.svd(B[g]); N_ = np.zeros((len(g) - int((z > 1e-6).sum()), 43)); N_[:, g] = u[:, int((z > 1e-6).sum()):].T; return N_
def told(C, z, F=None, guard=0., lags=LAGS, win=WIN, lam=1e-3):
    """The part of C (channels x n) that the loop signals z tell: least squares on z and its neighbours in time, in windows of `win` seconds that overlap by half and are faded into each other. Moments with very large z count less.
    guard: pairs whose gains differ a little let brain signal into the loops, and the regression would then take it out of the electrodes. What gain errors with this standard deviation would let in (F: rows of free_loops; C taken as brain) is added to the moments of z,
    so that weights shrink where the loops could hold brain signal, and hardly change where they hold clearly more than that."""
    n = C.shape[1]; Z = np.vstack([np.roll(z, l, 1) for l in lags]); s = np.median(np.abs(z), 1, keepdims=True) + 1e-9; w = 1 / np.maximum(1, (np.abs(z) / (6 * s)).max(0)); L = min(n, int(win * fs)); st = [0] if L == n else list(range(0, n - L, L // 2)) + [n - L]; out, den, f = np.zeros_like(C), np.zeros(n), np.hanning(L + 2)[1:-1]
    if guard: P = B @ np.vstack([C, -C[34:]]); D = np.abs(np.subtract.outer(lags, lags))
    for i, a in enumerate(st):
        q = slice(a, a + L); u = Z[:, q] * w[q]; A = u @ u.T; A = A + lam * np.trace(A) / len(A) * np.eye(len(A)); k = f.copy()
        if guard: r = {t: (P[:, q] * P[:, (np.arange(a, a + L) - t) % n] * w[q] ** 2).sum(1) for t in np.unique(D)}; A = A + guard ** 2 * np.block([[(F * r[t]) @ F.T for t in row] for row in D])
        G = np.linalg.solve(A, u @ (C[:, q] * w[q]).T).T
        if i == 0: k[:L // 2] = 1
        if i == len(st) - 1: k[L // 2:] = 1
        out[:, q] += (G @ Z[:, q]) * k; den[q] += k
    return out / den
def loop_share(C, z, parts=5, lam=1e-3):
    """Share of the power of C in delta, theta, alpha, beta and 31 to 45 Hz that the loop signals tell, on stretches of the run that were not used for the weights; median electrode. This much of the power is certainly not brain."""
    o = []; n = C.shape[1] - 2000; m = n // parts
    for lo, hi in ((1, 4), (4, 8), (8, 13), (13, 30), (31, 45)):
        y, v = band(C, lo, hi, 4)[:, 1000:-1000], band(z, lo, hi, 4)[:, 1000:-1000]; Z = np.vstack([np.roll(v, l, 1) for l in (-4, -2, 0, 2, 4)]); e = 0
        for i in range(parts): t = slice(i * m, (i + 1) * m); k = np.ones(n, bool); k[max(0, i * m - 100):(i + 1) * m + 100] = False; A = Z[:, k] @ Z[:, k].T; G = np.linalg.solve(A + lam * np.trace(A) / len(A) * np.eye(len(A)), Z[:, k] @ y[:, k].T).T; e = e + ((y[:, t] - G @ Z[:, t]) ** 2).sum(1)
        o.append(round(float(np.median(1 - e / (y[:, :parts * m] ** 2).sum(1))), 3))
    return o


# ---------------------------------------------------------------------------------------------------------------- whole chain
def clean(x, leads, sub, ratio=3., rounds=3, template=True, use_pump=True, space="electrodes", outside=True, beats=None, bad_step=True, heart_fn=None, follow=True, each=True, loops=False, guard=GUARD):
    """x: 43 x n pairs, uV, 250 Hz; leads: 2 x n heart leads. Returns electrodes (34 x n, uV), the lead used, R times in samples, rebuilt electrodes, log, parts.
    loops: the second version of the files, with the loops as sensors of artifact. The options between `sub` and `loops` are there for the tests: other people's heartbeat steps, given beats, single steps left out."""
    t0 = time.time(); left = LEFT_OUT[sub]; W, cut = matrix(left); n = x.shape[1]; EL = space == "electrodes"; ld = hp(leads - volume_mean(leads)) if template else hp(leads); X0 = hp(x - volume_mean(x)) if template else hp(x); C0 = (W @ X0)[:35] if EL else X0; elec = lambda C: np.vstack([C, -C[34:]]) if EL else W @ C      # 34 electrodes and the left mastoid; the right one is its negative
    def chain(C0, keep, beats, judge):
        back = h = np.zeros_like(C0); lead = None; why, good, st = {}, np.ones(34, bool), None
        for i in range(rounds):                                                                                          # first round: with the leak; then without
            Z = C0 + hp(volume_mean(back)) if i and template else C0; f0, peak = pump_rate((Z - h)[keep]); turns = pump_turns((Z - h)[keep], f0) if follow else f0 * np.arange(n) / fs; p = c7.pump(Z - h, turns) if use_pump and peak > PUMP else np.zeros_like(Z)
            if beats is None:
                if lead is None: w = [c7.heartbeats(e, (Z - p)[keep], 0, n)[1]["corr_ecg"] for e in ld]; lead = int(w[1] > w[0])
                r, info = heartbeats(ld[lead], (Z - p)[keep])
            else: r, info = np.asarray(beats, float), {}
            h = np.zeros_like(C0); h[keep], q = heart((Z - p)[keep], r, ratio, outside=outside) if heart_fn is None else heart_fn((Z - p)[keep], r); C = Z - p - h; mv, share = moved(C)
            if judge and (i == rounds - 1 or each and EL):
                new, *st = bad_electrodes(elec(C), good); why = {**new, **why}; good = np.array([c not in why for c in SCALP])
                if i < rounds - 1: keep = np.r_[np.flatnonzero(good), 34]; mv[:34][~good] = 0
            back = h + p + mv
        if st: info = dict(info, **{t: np.round(v, 2).tolist() for t, v in zip(("loudness", "to_pred", "corr_pred", "unlike"), st)})
        return C, r, why, lead or 0, dict(info, pump_hz=round(f0, 4), pump_peak=round(peak, 1), pump_drift=round(float(np.ptp(np.diff(turns))) * fs, 4), comps=int(q), moved=round(share, 4)), dict(Z=Z, p=p, h=h)
    allc = np.arange(35) if EL else np.array([i for i in range(43) if i + 1 not in left]); C, r, why, lead, log, parts = chain(C0, allc, beats, bad_step); F = free_loops(left)
    if EL: z0 = F @ X0; z = chain(z0, np.arange(len(z0)), r, False)[0]; log["loops"] = len(z0); log["loop_share"] = loop_share(C[:34], z)
    if EL and loops:
        C1, *_, l2, parts = chain(C0 - told(C0, z0, F, guard), allc, r, False); C = C1 - told(C1, z, F, guard); why, *st = bad_electrodes(elec(C), np.ones(34, bool)) if bad_step else ({}, None); log.update(comps=l2["comps"], moved=round(moved(C)[1], 4), loop_share_before=log["loop_share"], loop_share=loop_share(C[:34], z))
        if bad_step: log.update({t: np.round(v, 2).tolist() for t, v in zip(("loudness", "to_pred", "corr_pred", "unlike"), st)})
    E = elec(C); good = np.array([c not in why for c in SCALP]); bad = [c for c in SCALP if c in why]; j = np.flatnonzero(~good)
    if len(j): E[j] = predict(E, good, j)
    log = dict(log, lead=46 + lead, cut_off=cut, bad={c: why[c] for c in bad}, seconds=round(time.time() - t0)); return E[:34], ld[lead], r, bad, log, dict(parts, E=E, C0=C0, W=W)


# ---------------------------------------------------------------------------------------------------------------- run
LIMITS = dict(rebuilt=7, moved=.10, over500=.12, beats=.90, weak=.10, heart=.15)
def verdict(g):
    """Reasons why a run is still bad after cleaning (empty: fine), with the limits of clean768.py. More than 7 of 34 electrodes rebuilt (there 6 of 30); more than 10% of the volumes 3 times louder than the usual one (movement); more than 12% of the 2 s windows
    beyond 500 uV; heart lead and EEG agree on fewer than 90% of the beats, or more than 10% of the beats do not look like a beat; more than 15% of theta or alpha power (median electrode) still comes and goes with the heart."""
    L, q = LIMITS, g["quality"]; t = dict(channels=len(g["bad"]) > L["rebuilt"], movement=g["moved"] > L["moved"] or q["over500"] > L["over500"], beats=g["both"] < L["beats"] or g["weak"] > L["weak"], heart=max(q["heart"][1:3]) > L["heart"]); return [k for k, v in t.items() if v]
def one(a):
    run, out, loops = a; f = f"{out}/{run}"
    try:
        from quality116 import quality
        warnings.filterwarnings("ignore"); x, other, stim = read(run); Y, ecg, r, bad, log, _ = clean(x, other[2:], int(run[3:5]), loops=loops); n = Y.shape[1]; r = r[(r >= 0) & (r < n)]; os.makedirs(out + "/log", exist_ok=True)
        np.savez_compressed(f + ".part.npz", eeg=(Y * 1e-6).astype(np.float32), ecg=(ecg * 1e-6).astype(np.float32), stim=stim.astype(np.float32), sfreq=250., channels=np.array(SCALP), trig=np.arange(NVOL) * TR / fs, rpeaks=r / fs, bad=np.array(bad, dtype="U4"), n_beats=log["n_beats"], hr=log["hr"])
        log = dict(run=run, n=n, **log, quality=quality(Y, r, log["pump_hz"])); log["still_bad"] = verdict(log); json.dump(log, open(f"{out}/log/{run}.json", "w"), default=float); os.replace(f + ".part.npz", f + ".npz"); return json.dumps(log, default=float)
    except Exception as e:
        import traceback; return json.dumps(dict(run=run, error=repr(e), at=traceback.format_exc()[-600:]))
def table(out):
    R = [json.load(open(f)) for f in sorted(glob.glob(out + "/log/*.json"))]
    print("run          beats  rate | moved >500uV | power tied to the heart, %: delta theta alpha beta | power told by the loops, %: delta theta alpha beta | loudness, uV: delta theta alpha beta | rebuilt electrodes | still bad")
    for g in R: q = g["quality"]; print(f"{g['run']:12s} {g['n_beats']:5d} {g['hr']:5.1f} | {100 * g['moved']:4.1f} {100 * q['over500']:4.1f} |", *(f"{100 * v:4.0f}" for v in q["heart"]), "|", *(f"{100 * v:4.0f}" for v in g["loop_share"][:4]), "|", *(f"{v:5.1f}" for v in q["rms"][:4]), "|", " ".join(g["bad"]) or "-", "|", " ".join(g["still_bad"]) or "-")
    print(len(R), "runs,", sum(bool(g["still_bad"]) for g in R), "still bad:", ", ".join(f"{g['run']} ({' '.join(g['still_bad'])})" for g in R if g["still_bad"]))
if __name__ == "__main__" and len(sys.argv) > 2:
    from multiprocessing import Pool
    if sys.argv[1] == "fetch": f, J, P = fetch, sys.argv[3:], sys.argv[2]
    if sys.argv[1] in ("run", "loops"): f, J, P = one, [(s, sys.argv[2], sys.argv[1] == "loops") for s in sys.argv[4:]], sys.argv[3]
    if sys.argv[1] in ("fetch", "run", "loops"):
        with Pool(int(P), maxtasksperchild=4) as p:
            for line in p.imap_unordered(f, J): print(line, flush=True)
        print("DONE", sys.argv[1], len(J))
    if sys.argv[1] == "list": table(sys.argv[2])
