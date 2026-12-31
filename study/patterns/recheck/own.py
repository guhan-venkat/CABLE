"""The EEG-fMRI maps once more, written from the description alone: raw files in, no code of the project used.

    python own.py nb|rest OUT.npz [PROCS]

For every scan and every volume k from 12 on: the 2 s of EEG whose middle lies D seconds before the middle of the volume (trigger k + 1.05 s), Hann window, power in 22 bands of 2 Hz, log.
r over volumes between each of 26 x 22 powers and each signal, Fisher z, one map per scan. D from -10.35 to 25.65 s (negative: EEG after the volume).
Signals: real (7), cable (7), siren, sparcnet, mel (7 each), real_in, cable_in (6 each, own global signal regressed out), loud (minus the overall log power 8.05 s before), idx (alpha minus theta 4.05 s before);
real_heart, real_sham (7 each): partial r, heart rate and variability from 4 s after to 24 s before the volume taken out of both sides; sham: the heart of the next person."""
import glob, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
from scipy.signal import butter, filtfilt
TR = 2.1
CH = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fpz Fz Cz Pz POz Oz FT9 FT10 TP9 TP10".split()
D = np.round(np.arange(-15, 31) * .8 + 1.65, 4); LO = 1 + 2 * np.arange(22)
ARMS = [("real", 7), ("cable", 7), ("siren", 7), ("sparcnet", 7), ("mel", 7), ("real_in", 6), ("cable_in", 6), ("loud", 1), ("idx", 1), ("real_heart", 7), ("real_sham", 7)]

def load_nb(run):
    from scipy.io import loadmat
    import pandas as pd
    b = "/data/evidence/neurobolt_data/"; m = loadmat(f"{b}EEG/{run}_eeg.set", squeeze_me=True, struct_as_record=False); g = (lambda k: getattr(m["EEG"], k)) if "EEG" in m else m.__getitem__
    fs, nc, n = float(g("srate")), int(g("nbchan")), int(g("pnts")); raw = np.fromfile(f"{b}EEG/{run}_eeg.fdt", "<f4").reshape(n, nc).T      # EEGLAB writes all channels of one sample, then the next sample
    name = [str(c.labels).strip().rstrip("'").lower() for c in np.atleast_1d(g("chanlocs"))]; trig = np.array([(float(e.latency) - 1) / fs for e in g("event") if str(e.type).strip() == "R149"])
    T = pd.read_pickle(f"{b}fMRI_difumo/{run}_difumo64_roi.pkl"); return raw[[name.index(c.lower()) for c in CH]].astype(float), fs, trig, T.to_numpy(float), [str(c).lower() for c in T.columns]
def load_rest(run):
    z = np.load(f"/data/evidence4/bridge009/ds003768/eeg26/{run}.npz"); f = np.load(f"/data/fmri2/rest/sub-{run[3:5]}-run{int(run[-2:])}.npz"); name = [str(c).lower() for c in z["channels"]]
    return z["eeg"][[name.index(c.lower()) for c in CH]].astype(float), float(z["sfreq"]), z["trig"].astype(float), f["roi"].astype(float), [str(c).lower() for c in f["roi_names"]]
def seven(Y, cols):
    """the seven signals by name, standardised, low-pass 0.15 Hz forwards and backwards"""
    want = ["cuneus", "heschl", "middle frontal gyrus anterior", "precuneus anterior", "putamen", "thalamus", "global signal clean"]
    i = [next(j for j, c in enumerate(cols) if (c.startswith(w) if w == "heschl" else c == w)) for w in want]; y = Y[:, i]; y = (y - y.mean(0)) / y.std(0); b, a = butter(5, .15, fs=1 / TR); y = filtfilt(b, a, y, axis=0); return (y - y.mean(0)) / y.std(0)
def power(x, fs, trig, vol, delay):
    """log power, volumes x (26 x 22), and which volumes have a usable window"""
    L = int(round(2 * fs)); s = np.round((trig[vol] + TR / 2 - delay - 1.) * fs).astype(int); ok = (s >= 0) & (s + L <= x.shape[1]); out = np.full((len(vol), 26, 22), np.nan)
    w = x[:, s[ok][:, None] + np.arange(L)]; w = w - w.mean(2, keepdims=True); big = np.abs(w).max((0, 2)) > 500; h = .5 - .5 * np.cos(2 * np.pi * np.arange(L) / L); P = np.abs(np.fft.rfft(w * h, axis=2)) ** 2; f = np.arange(P.shape[2]) * fs / L
    B = np.stack([P[:, :, (f >= lo) & (f < lo + 2)].sum(2) for lo in LO], 2); B = np.log(B + 1e-9).transpose(1, 0, 2); B[big] = np.nan; out[ok] = B; out = out.reshape(len(vol), -1); return out, np.isfinite(out).all(1)
def out_of(Y, C): C = np.c_[np.ones(len(C)), C]; return Y - C @ np.linalg.lstsq(C, Y, rcond=None)[0]
def heart(f, t):
    """heart rate and log variability of the beats at times t - lag, lag from -4 to 24 s in steps of 2 s"""
    b = np.sort(np.load(f)["t"]); rr = np.diff(b); ok = (rr > .4) & (rr < 1.8); tb, rr = b[1:][ok], rr[ok]; g = np.arange(0, max(tb[-1], t.max()) + 30, .2); hr = np.interp(g, tb, 60 / rr); k = np.ones(20) / 20; hr = np.convolve(np.pad(hr, 10, "edge"), k, "same")[10:-10]
    dv = np.interp(g, tb[1:], np.abs(np.diff(rr))); k = np.ones(60) / 60; dv = np.log(np.convolve(np.pad(dv, 30, "edge"), k, "same")[30:-30] + .005); return np.concatenate([np.interp((t[:, None] - np.arange(-4, 25, 2)[None]).clip(0), g, q) for q in (hr, dv)], 1)
def r_to_z(S, X): S, X = S - S.mean(0), X - X.mean(0); return np.arctanh((S.T @ X) / np.sqrt((S ** 2).sum(0)[:, None] * (X ** 2).sum(0)[None]))
def scan(a):
    set_, run, P, hf, hf_other = a; x, fs, trig, Y, cols = (load_nb if set_ == "nb" else load_rest)(run); n = min(len(trig), len(Y)); vol = np.arange(12, n); y = seven(Y[:n], cols)[vol]
    assert len(P["cable"]) == len(vol), (run, len(P["cable"]), len(vol)); LP = [power(x, fs, trig, vol, d) for d in D]; at = lambda d: int(np.argmin(np.abs(D - d)))
    fill = lambda v: np.where(np.isfinite(v), v, np.nanmean(v)); q8 = LP[at(8.05)][0].reshape(len(vol), 26, 22); q4 = LP[at(4.05)][0].reshape(len(vol), 26, 22); po = [CH.index(c) for c in "P3 P4 O1 O2 P7 P8 Pz POz Oz".split()]
    loud = -fill(q8.mean((1, 2)))[:, None]; idx = fill(q4[:, po][:, :, 4:6].mean((1, 2)) - q4[:, po][:, :, 1:3].mean((1, 2)))[:, None]; none = np.random.default_rng(0).standard_normal((len(vol), 7))
    S = np.concatenate([y, P["cable"], P.get("siren", none), P.get("sparcnet", none), P.get("mel", none), out_of(y[:, :6], y[:, 6:]), out_of(P["cable"][:, :6], P["cable"][:, 6:]), loud, idx], 1)
    t = trig[vol] - trig[0] + TR / 2; C = [heart(f, t) for f in (hf, hf_other)]; Z = np.full((sum(k for _, k in ARMS), 572, len(D)), np.nan, np.float32)
    for q, (X, ok) in enumerate(LP): Z[:, :, q] = np.concatenate([r_to_z(S[ok], X[ok])] + [r_to_z(out_of(y[ok], c[ok]), out_of(X[ok], c[ok])) for c in C])
    zs = lambda v: (v - v.mean(0)) / v.std(0); r = (zs(y) * zs(P["cable"])).mean(0); sh = [float(np.mean([np.corrcoef(y[max(0, -k):len(y) - max(0, k), j], P["cable"][max(0, k):len(y) - max(0, -k), j])[0, 1] for j in range(7)])) for k in (-2, -1, 0, 1, 2)]
    return run, Z, r, sh, float(np.mean([ok.mean() for _, ok in LP[16:]])), n, len(trig), len(Y), float(np.abs(np.diff(trig) - TR).max()), (float(np.abs(y - P["y"]).max()) if "y" in P else np.nan)
def predictions(set_):
    out = {}; src = dict(nb=dict(cable="/data/out/c/C1a_to/*.npz", siren="/data/out/nets_pull/nets_test/siren/nb_loso_*.npz", sparcnet="/data/out/nets_pull/nets_test/sparcnet/nb_loso_*.npz", mel="/data/out/c/C1a_mel2/mel2_mlp_*.npz"),
                         rest=dict(cable="/data/out/c/C3_to/*.npz", siren="/data/out/nets_pull/nets_c3/siren/*.npz", sparcnet="/data/out/nets_pull/nets_c3/sparcnet/*.npz", mel="/data/out/c/C3_mel2_train/mel2_mlp_*.npz"))[set_]
    for a, g in src.items():
        for f in sorted(glob.glob(g)):
            z = np.load(f)
            for k in z.files:
                p = k.split("|"); keep = (a == "cable" and p[0] == "ens") or (a == "mel" and p[0] in "py") or (a in ("siren", "sparcnet") and len(p) == 1 and k.startswith("sub"))
                if keep: d = out.setdefault(p[-1], {}); q = "y" if p[0] == "y" else a; assert q not in d, (f, k); d[q] = z[k].astype(float)
    return out
if __name__ == "__main__":
    import multiprocessing as mp
    set_, out = sys.argv[1:3]; t0 = time.time(); P = predictions(set_); runs = sorted(r for r in P if "cable" in P[r]); people = sorted({r[:5] for r in runs}); H = "/data/evidence/bridge009/heart/nb" if set_ == "nb" else "/data/evidence4/bridge009/heart/rest"
    other = lambda r: next(q for q in sorted(runs, key=lambda q: ((people.index(q[:5]) - people.index(r[:5]) - 1) % len(people), q))); J = [(set_, r, P[r], f"{H}/{r}.npz", f"{H}/{other(r)}.npz") for r in runs]; print(set_, len(runs), "scans", len(people), "people; arms", sorted(P[runs[0]]), flush=True); got = {}
    it = map(scan, J) if len(sys.argv) < 4 or sys.argv[3] == "1" else mp.get_context("spawn").Pool(int(sys.argv[3])).imap_unordered(scan, J)
    for o in it: got[o[0]] = o; print(o[0], "r", np.round(o[2], 3), "shifted -2..2", np.round(o[3], 3), "usable", round(o[4], 3), "volumes", o[5:8], "trigger step off by", round(o[8], 4), "target gap", round(o[9], 6), f"{time.time() - t0:.0f}s", flush=True)
    np.savez(out, runs=np.array(runs), D=D, r=np.array([got[r][2] for r in runs]), Z=np.stack([got[r][1] for r in runs])); print("OWN_DONE", f"{time.time() - t0:.0f}s")
