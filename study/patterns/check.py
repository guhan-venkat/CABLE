"""The maps computed a second way, straight from the EEG files and the fMRI tables, without the feature cache, the row rule or any function of the model.

    python check.py C1a|C3 MAPS_DIR [PROCS]

For a few cells (electrode by name, one 2 Hz band, one signal by name): the 2 s of EEG around the moment that lies D seconds before the middle of a volume (triggers of the file), Hann window, FFT,
log power; r with the raw fMRI column (its own 0.15 Hz low-pass; no other step) over volumes 12 to the end; D from -12 to 25.65 s (negative: EEG after the volume).
Printed: the mean curve over people, the same curve out of maps.py, and how far the two are apart. Wrong channel order, band, sign or delay would show here."""
import os, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.signal import butter, filtfilt
CELLS = [("O2", 9, "cuneus", 0), ("Pz", 9, "cuneus", 0), ("Pz", 11, "thalamus", 5), ("P4", 11, "thalamus", 5), ("Fp1", 1, "global signal clean", 6), ("T8", 3, "global signal clean", 6), ("C3", 19, "global signal clean", 6), ("Pz", 9, "heschl's gyrus", 1)]
CH = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fpz Fz Cz Pz POz Oz FT9 FT10 TP9 TP10".split(); D = np.arange(-15, 31) * .8 + 1.65

def files(set_):
    if set_ == "C1a": R = Path("/data/evidence/neurobolt_data"); return [(p.name[:12], p, R / f"fMRI_difumo/{p.name[:12]}_difumo64_roi.pkl") for p in sorted((R / "EEG").glob("*_eeg.set"))]
    E, F = Path("/data/evidence4/bridge009/ds003768/eeg26"), Path("/data/fmri2/rest"); return [(p.stem, p, F / f"sub-{p.stem[3:5]}-run{int(p.stem[-2:])}.npz") for p in sorted(E.glob("*.npz"))]
def read(set_, e, f):
    """EEG in uV, its channel names, sampling rate, trigger times in s, fMRI table, its column names"""
    if set_ == "C1a":
        import mne, pandas as pd
        raw = mne.io.read_raw_eeglab(e, preload=True, verbose="ERROR"); t = np.array([o for o, d in zip(raw.annotations.onset, raw.annotations.description) if d.strip() == "R149"]); T = pd.read_pickle(f); return raw.get_data() * 1e6, list(raw.ch_names), float(raw.info["sfreq"]), t, T.to_numpy(float), [str(c) for c in T.columns]
    z, y = np.load(e), np.load(f); return z["eeg"].astype(float), [str(c) for c in z["channels"]], float(z["sfreq"]), z["trig"].astype(float), y["roi"].astype(float), [str(c) for c in y["roi_names"]]
def one(a):
    set_, n, e, f = a; x, ch, sf, trig, Y, cols = read(set_, e, f); cols = [c.lower().replace("’", "'") for c in cols]; low = [c.lower() for c in ch]; nv = min(len(trig), len(Y)); L = int(round(2 * sf)); w = np.hanning(L); fr = np.fft.rfftfreq(L, 1 / sf); out = np.full((len(CELLS), len(D)), np.nan); vol = np.arange(12, nv); b, a_ = butter(5, .15 / (.5 / 2.1)); P = {}
    for q, dl in enumerate(D):
        i0 = np.round((trig[vol] + 1.05 - dl) * sf).astype(int) - L // 2; ok = (i0 >= 0) & (i0 + L <= x.shape[1])
        for c in {c for c, *_ in CELLS}: s = x[low.index(c.lower())][i0[ok][:, None] + np.arange(L)]; P[c] = np.abs(np.fft.rfft((s - s.mean(1, keepdims=True)) * w, axis=1)) ** 2; big = np.abs(s).max(1) > 500; P[c][big] = np.nan
        for k, (c, lo, sig, _) in enumerate(CELLS):
            y = Y[:nv, cols.index(sig)]; y = filtfilt(b, a_, (y - y.mean()) / y.std())[vol][ok]; p = np.log(P[c][:, (fr >= lo) & (fr < lo + 2)].mean(1)); g = np.isfinite(p); out[k, q] = np.corrcoef(p[g], y[g])[0, 1]
    return n, out
if __name__ == "__main__":
    import multiprocessing as mp
    set_, d = sys.argv[1:3]; t0 = time.time(); Z = np.load(f"{d}/maps_{set_}.npz"); M, people, dl = Z["raw|real"], [str(p) for p in Z["people"]], Z["delay"]
    if set_ == "C1a": names = None
    else: sys.path[:0] = [str(Path(__file__).resolve().parent)]; import cablea; names = cablea.names_of("c3_folds.json")
    J = [(set_, *f) for f in files(set_) if names is None or f[0] in names]; print(set_, len(J), "scans")
    with mp.get_context("spawn").Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 2) as pool: got = dict(pool.imap_unordered(one, J))
    assert {n.split("-scan")[0] for n in got} == set(people); mine = np.array([np.mean([np.arctanh(v) for n, v in got.items() if n.startswith(p + "-")], 0) for p in people]); np.set_printoptions(linewidth=250, precision=2, suppress=True); at = [int(np.argmin(np.abs(D - x))) for x in dl]; assert np.abs(D[at] - dl).max() < 1e-6
    print("delays", D[::3].round(1))
    for k, (c, lo, sig, s) in enumerate(CELLS):
        old = M[:, s, CH.index(c), (lo - 1) // 2]; new = mine[:, k][:, at]; j = int(np.argmax(np.abs(old.mean(0)))); h = int(np.argmax(np.abs(mine[:, k].mean(0))))
        print(f"{c:4s} {lo:2d}-{lo + 2:2d} Hz {sig[:16]:16s} maps.py peak {old.mean(0)[j]:+.3f} at {dl[j]:.2f} s | second way {mine[:, k].mean(0)[h]:+.3f} at {D[h]:.2f} s | mean curves: r {np.corrcoef(old.mean(0), new.mean(0))[0, 1]:.4f}, largest gap {np.abs(old.mean(0) - new.mean(0)).max():.3f} | person by person r {np.corrcoef(old.ravel(), new.ravel())[0, 1]:.4f}"); print("     second way, from EEG 10 s after to 25 s before:", mine[:, k].mean(0)[::3])
    np.savez(f"{d}/check_{set_}.npz", mine=mine, D=D); print("CHECK_DONE", f"{time.time() - t0:.0f}s")
