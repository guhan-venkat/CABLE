"""The cleaned EEG of every recording, read the way CABLE's features read it, and what the control runs of Part S need from it.

    python eegs.py cross SET PROCS      WORK/cross/{set}/{run}.npz : S (0.8 s bins x 22 x pairs), real cross-spectral matrices of 2 s Hann windows, 2 Hz bins, average reference;
                                                                    V (bins x 7 x pairs), band covariances over their trace + 1e-6 I.  Same formulas as b9feat2.freq_aligned_spectra and recentred_cov, before any whitening
    python eegs.py aux nb PROCS         WORK/aux/{run}.npz : the same log power (22 bins) of channels that are not scalp EEG: mono (EMG1-3, EOG1-2 as recorded), diff (EMG1-EMG2, EMG2-EMG3, EOG1-EOG2), loops (CWL1-4, 16 recordings)
    python eegs.py check SET            whitening rebuilt from the stored matrices against the stored features of CABLE
SET: nb | rest | odd | ucl | nat (NATVIEW, first day, on its own machine). Pairs: upper triangle of 26 x 26."""
import os, sys; from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt
WORK = Path(os.environ.get("WORK", "/home/ubuntu/w")); COMMON = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 'Fpz', 'Fz', 'Cz', 'Pz', 'POz', 'Oz', 'FT9', 'FT10', 'TP9', 'TP10']
B7 = [(1, 4), (4, 8), (8, 10), (10, 13), (13, 20), (20, 30), (30, 45)]; IU = np.triu_indices(26); C = 26
NB = Path("/data/evidence/neurobolt_data/EEG"); REST = Path("/sleep/eeg2b/rest"); FEAT = dict(nb=("/data/evidence/bridge009/feat2", ""), rest=("/sleep/evidence4/bridge009/ds003768/cache3", "v26_"), odd=("/data/ev116/bridge009/ds000116/cache3", "v26_"), ucl=("/data/evidence/ucl/cache3", "v26_"), nat=("/data/natm/ev/bridge009/ds003768/cache3", "v26_"))
def stems(set_):
    import json
    used = set(json.loads(Path("/data/folds2/c3_folds.json").read_text())["runs"]) if set_ == "rest" else None; return sorted(f.stem for f in Path(FEAT[set_][0]).glob("*.npz") if used is None or f.stem in used)
def feats(set_, n): d, pre = FEAT[set_]; z = np.load(f"{d}/{n}.npz"); return {k: z[pre + k] for k in ("fa_cf2", "rc_cc7_2", "cf2")}
def raw_nb(n):
    import mne
    r = mne.io.read_raw_eeglab(NB / f"{n}_eeg.set", preload=True, verbose="ERROR"); return r.get_data() * 1e6, [c.replace("'", "").replace("FPz", "Fpz") for c in r.ch_names], float(r.info["sfreq"])
def eeg(set_, n):
    """26 channels in microvolts, sampling rate; sample 0 is the first volume trigger"""
    if set_ == "nb": x, c, sf = raw_nb(n); return x[[c.index(q) for q in COMMON]], sf
    if set_ == "rest":
        sys.path[:0] = ["/sleep/code/sleep"]; from sleep768 import vu26
        z = np.load(REST / f"sub-{n[3:5]}_run-{int(n[-2:])}.npz"); sf = float(z["sfreq"]); assert z["trig"][0] == 0; return vu26(z["eeg"].astype(float) * 1e6, [str(q) for q in z["channels"]], sf), sf
    if set_ == "ucl": n = f"sub{n[4:6]}-scan{int(n[-1]):02d}"
    z = np.load(Path({"odd": "/data/ev116/bridge009/ds000116/eeg26", "ucl": "/data/evidence/ucl/eeg26", "nat": "/data/natm/eeg26"}[set_]) / f"{n}.npz"); assert z["trig"][0] == 0; assert [str(q) for q in z["channels"]] == COMMON, z["channels"]; return z["eeg"].astype(float), float(z["sfreq"])
def cross(x, sf, nb, w=2.0):
    """S and V of one recording before whitening"""
    ends = np.round((np.arange(nb) + 1) * .8 * sf).astype(int); xa = x - x.mean(0, keepdims=True); L = int(round(w * sf)); han = np.hanning(L); f = np.fft.rfftfreq(L, 1 / sf); xb = sosfilt(butter(4, [1, 45], btype="band", fs=sf, output="sos"), xa, axis=1)
    masks = [(f >= lo) & (f < lo + 2) for lo in range(1, 45, 2)]; S = np.full((nb, 22, len(IU[0])), np.nan, np.float32); V = np.full((nb, 7, len(IU[0])), np.nan, np.float32); ok = [k for k, e in enumerate(ends) if e - L >= 0 and e <= x.shape[1]]
    for k in ok:
        Z = np.fft.rfft(xb[:, ends[k] - L:ends[k]] * han, axis=1)
        for b, m in enumerate(masks): S[k, b] = np.real(Z[:, m] @ Z[:, m].conj().T)[IU] / m.sum()
    for b, (lo, hi) in enumerate(B7):
        y = sosfilt(butter(4, [lo, hi], btype="band", fs=sf, output="sos"), xa, axis=1)
        for k in ok: cv = np.cov(y[:, ends[k] - L:ends[k]]); V[k, b] = (cv / np.trace(cv) + 1e-6 * np.eye(len(x)))[IU]
    return S, V
def full(u): m = np.zeros(u.shape[:-1] + (C, C)); m[..., IU[0], IU[1]] = u; m[..., IU[1], IU[0]] = u; return m
def inv_half(R): w, V = np.linalg.eigh(R); return (V / np.sqrt(np.maximum(w, 1e-12))[..., None, :]) @ np.swapaxes(V, -1, -2)
SC = np.where(IU[0] == IU[1], 1., np.sqrt(2.))
def logdiag(S, W=None):
    """log power of every channel and bin; W: one whitening matrix per bin"""
    if W is None: d = full(S)[..., range(C), range(C)]
    else: d = np.concatenate([np.einsum("bij,tbjk,bik->tbi", W, full(s), W, optimize=True) for s in np.array_split(S, max(1, len(S) // 200))])
    return np.swapaxes(np.log(np.maximum(d, 1e-30)), 1, 2).reshape(len(S), -1).astype(np.float32)
def logm(V, W=None):
    out = []
    for v in np.array_split(V, max(1, len(V) // 200)):
        ok = np.isfinite(v).all((1, 2)); o = np.full(v.shape, np.nan)
        if ok.any(): m = full(v[ok]); m = m if W is None else W @ m @ W; w, Q = np.linalg.eigh(m); o[ok] = ((Q * np.log(np.clip(w, 1e-9, None))[..., None, :]) @ np.swapaxes(Q, -1, -2))[..., IU[0], IU[1]] * SC
        out.append(o)
    return np.swapaxes(np.concatenate(out), 1, 2).reshape(len(V), -1).astype(np.float32)
def means(S, V, ok):
    """average matrices of one recording, brought to the same size (trace = 26)"""
    a, b = full(np.nanmean(S[ok].astype(float), 0)), full(np.nanmean(V[ok].astype(float), 0)); return a / (np.trace(a, axis1=1, axis2=2)[:, None, None] / C), b / (np.trace(b, axis1=1, axis2=2)[:, None, None] / C)
def one_cross(a):
    set_, n = a; out = WORK / "cross" / set_ / f"{n}.npz"
    if out.exists(): return n, "there"
    f = feats(set_, n); nb = len(f["cf2"]); x, sf = eeg(set_, n); S, V = cross(x, sf, nb); ok = np.isfinite(f["cf2"]).all(1) & np.isfinite(S[:, 0, 0]); ms, mv = means(S, V, ok); out.parent.mkdir(parents=True, exist_ok=True); np.savez(f"{out}.tmp.npz", S=S, V=V, ms=ms, mv=mv, ok=ok); os.replace(f"{out}.tmp.npz", out); return n, nb, round(float(ok.mean()), 3)
def power(x, sf, nb, w=2.0):
    ends = np.round((np.arange(nb) + 1) * .8 * sf).astype(int); L = int(round(w * sf)); han = np.hanning(L); f = np.fft.rfftfreq(L, 1 / sf); xb = sosfilt(butter(4, [1, 45], btype="band", fs=sf, output="sos"), x, axis=1); o = np.full((nb, len(x), 22), np.nan)
    for k, e in enumerate(ends):
        if e - L >= 0 and e <= x.shape[1]: P = np.abs(np.fft.rfft(xb[:, e - L:e] * han, axis=1)) ** 2; o[k] = np.log(np.stack([P[:, (f >= lo) & (f < lo + 2)].mean(1) for lo in range(1, 45, 2)], 1) + 1e-30)
    return o.reshape(nb, -1).astype(np.float32)
def one_aux(a):
    _, n = a; nb = len(feats("nb", n)["cf2"]); x, c, sf = raw_nb(n); g = lambda *q: x[[c.index(k) for k in q]]; o = dict(mono=power(g("EMG1", "EMG2", "EMG3", "EOG1", "EOG2"), sf, nb), diff=power(np.stack([g("EMG1")[0] - g("EMG2")[0], g("EMG2")[0] - g("EMG3")[0], g("EOG1")[0] - g("EOG2")[0]]), sf, nb))
    if "CWL1" in c: o["loops"] = power(g("CWL1", "CWL2", "CWL3", "CWL4"), sf, nb)
    (WORK / "aux").mkdir(parents=True, exist_ok=True); np.savez(WORK / "aux" / f"{n}.npz", **o); return n, {k: (v.shape, round(float(np.nanstd(v)), 2)) for k, v in o.items()}, "flat channels", [q for q, v in zip(c, x.std(1)) if v < 1e-3]
def check(set_):
    for n in stems(set_)[:2]:
        z = np.load(WORK / "cross" / set_ / f"{n}.npz"); f = feats(set_, n); S, V = z["S"].astype(float), z["V"].astype(float); nb = len(S); a, b = np.zeros((22, C, C)), np.zeros((7, C, C)); na = nb_ = 0; k0 = min(200, nb); e1, e2 = [], []; W1 = W2 = None
        for k in range(k0):
            if k % 10 == 0 and na: R = a / na; W1 = inv_half(R + 1e-3 * np.trace(R, axis1=1, axis2=2)[:, None, None] / C * np.eye(C)); W2 = inv_half(b / na)
            if not np.isfinite(S[k, 0, 0]): continue
            if W1 is not None: e1.append(np.abs(logdiag(S[k:k + 1], W1)[0] - f["fa_cf2"][k]).max()); e2.append(np.abs(logm(V[k:k + 1], W2)[0] - f["rc_cc7_2"][k]).max())
            a += full(S[k]); b += full(V[k]); na += 1
        print(set_, n, "largest difference from CABLE's stored features, spectra", max(e1), "covariances", max(e2), flush=True)
if __name__ == "__main__":
    import multiprocessing as mp
    what, set_ = sys.argv[1:3]
    if what == "check": check(set_); sys.exit()
    with mp.get_context("spawn").Pool(int(sys.argv[3])) as pool:
        for x in pool.imap_unordered(dict(cross=one_cross, aux=one_aux)[what], [(set_, n) for n in stems(set_)]): print(*x, flush=True)
    print("EEGS_DONE", what, set_)
