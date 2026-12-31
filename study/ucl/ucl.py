"""UCL resting EEG-fMRI (OSF 94c5t, CC BY 4.0): 16 adults, eyes open, 300 volumes, TR 2.16 s -> the same files as ds003768 and ds000116.

    python ucl.py STAGE PROCS [IDS]        stages, in this order: eeg, fmri, feat        IDS like 32,35

This is the final test set. Nothing here relates EEG to fMRI: `feat` writes features and targets side by side and compares nothing.
EEG is the authors' corrected 250 Hz export (heartbeat/heart.py tests what their heartbeat step does). fMRI: the functions of
../fmri/fmri2.py. Features: the registered b9feat2.py and b9ext.py. Targets: ../fmri/retarget.py. All of them unchanged.
Facts of this dataset that go in:
  1. the slice step is 4 mm (3 mm slices + 1 mm gap, README); the NIfTI headers hold the slice thickness, 3 mm;
  2. TR is 2.16 s (README, and the scanner noise in the EEG); the headers hold 0.072 s, the time per slice;
  3. slice order is not in the header or README, so there is no slice timing correction (all slices are given the middle of the TR);
  4. no dummy scans were dropped: volume 0 is 22 to 30 % too bright. The first five volumes stay out of every fit (the authors
     dropped the same five) and are filled with the value of volume 5, so volume k still belongs to trigger k (checks.py hold);
  5. the T1 reaches far down the neck, which starts the EPI-to-T1 match 3 cm too low; `steady` starts it from the two brains alone;
  6. person 32's EEG file stops 52 ms before the end of the last volume. So that every run has the same volumes and windows, features,
     targets and network files use volumes 0 to 298 for everybody. The eeg and fmri files keep all 300.
Two rules leave a channel out; where the 26-channel layout needs it, it is interpolated. No EEG of its own place: its 1-45 Hz signal correlates
less than .5 with what the other channels predict there (`fit`). An electrode without contact can still look like others, because it records the
reference: P8 and PO9 of person 46 have r .8 with each other and 0 with their places. Dead or wild: the project's rule for all sets
(../eeg/export_check.py), size below .1 or above 5 times the median channel.
Two forward-only filters. High-pass 0.1 Hz: electrode drift would otherwise trip the 500 uV artefact flag of the feature code. Notch at 50 Hz:
London mains hum is half of the power in P9 of person 42, from which TP9 is rebuilt (channels with more than that are left out by the first rule);
the other sets have almost none, so a network trained on them has never seen it. UCL_HP=0 and UCL_NOTCH=0 switch them off."""
import glob, json, os, re, sys, time, warnings
os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "3"); os.environ.setdefault("OMP_NUM_THREADS", "3"); os.environ.setdefault("ANTS_RANDOM_SEED", "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore"); warnings.filterwarnings("ignore")
import multiprocessing as mp
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path += [str(p) for p in (HERE.parent / "fmri", HERE.parent / "fair/stub", HERE.parents[1] / "experiments/bridge009")]
import b9ext                                                              # registered code of the ds003768 rest runs
TR, NVOL, NUSE, NSLICE, HOLD, FS = 2.16, 300, 299, 30, 5, 250
OUT = Path(os.environ.get("UCL_OUT", "/data/ucl")); SRC = Path(os.environ.get("UCL_SRC", "/data/raw")); TMP = os.environ.get("UCL_TMP", "/data/tmp")
IDS = ["32", "35", "36", "37", "38", "39", "40", "42", "43", "44", "45", "46", "47", "48", "49", "50"]                 # 41 was a duplicate, taken out by the authors
VU26 = b9ext.VU26


# ---------------------------------------------------------------------------------------------------------------- EEG
def text(p): return open(p, "rb").read().decode("utf-8", "replace").replace("\r", "")
def pos(t, kind): return np.array([int(v) - 1 for v in re.findall(rf"^Mk\d+={kind},(\d+),", t, re.M)])   # 0-based samples


def export(i):
    """authors' corrected EEG: names, 64 x T in uV at 250 Hz, sample of each volume start, sample of each heartbeat mark"""
    d = glob.glob(f"{SRC}/EEG*/{i}/export/")[0]; h = text(glob.glob(d + "*.vhdr")[0]); m = text(glob.glob(d + "*.vmrk")[0]); x = np.fromfile(glob.glob(d + "*.dat")[0], "<f4")
    n = re.findall(r"^Ch\d+=([^,]+),,,µV$", h, re.M); assert len(n) == 64 and "BinaryFormat=IEEE_FLOAT_32" in h and "SamplingInterval=4000" in h
    x = x.reshape(64, -1) if "=VECTORIZED" in h else x.reshape(-1, 64).T
    return [{"O9": "I1", "O10": "I2"}.get(c, c) for c in n], x.astype(float), pos(m, "Scanner,Scan Start"), pos(m, "Pulse Artifact,R")


def band(x, lo=1, hi=45):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo, hi], btype="band", fs=FS, output="sos"), x, axis=-1)


def places(names):
    """electrode places in m (MNE's standard_1005, as in b9ext.vu26) and their directions from the centre of the sphere that fits them best"""
    import mne
    p = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]; q = np.array([p[c] for c in names]); o = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q ** 2).sum(1), rcond=None)[0][:3]; return q, (q - o) / np.linalg.norm(q - o, axis=1, keepdims=True)


def fit(y, names):
    """r of every channel with the signal that spherical splines predict at its place from the channels in use, and which channels are in use.
    The worst below .5 goes out, one at a time, until none is left; then channels that fit after all, now that the bad ones are gone, come back"""
    from mne.channels.interpolation import _make_interpolation_matrix as spline
    u = places(names)[1]; C = np.cov(y); n = len(names); use = set(range(n))
    def r(c): k = sorted(use - {c}); w = spline(u[k], u[[c]])[0]; return float(w @ C[k, c] / np.sqrt(w @ C[np.ix_(k, k)] @ w * C[c, c]))
    while True:
        q = {c: r(c) for c in use}; c = min(q, key=q.get)
        if q[c] >= .5: break
        use.remove(c)
    while True:
        q = {c: r(c) for c in range(n) if c not in use}; c = max(q, key=q.get, default=None)
        if c is None or q[c] < .5: break
        use.add(c)
    own, used_ = np.array([r(c) for c in range(n)]), np.array([c in use for c in range(n)]); assert own[used_].min() >= .5; return own, used_


def size(x, names):
    """size of every channel as the project's rule measures it: SD after the networks' 0.5 Hz filter, median over the 16 s windows before the volumes, over that of the median channel of the 26"""
    import mne
    y = mne.filter.filter_data(x, float(FS), .5, None, verbose="ERROR"); s = np.median([y[:, k - 4000:k].std(1) for k in range(8 * 540, y.shape[1], 540)], 0); return s / np.median(s[[k for k, c in enumerate(names) if c in VU26]])


def scan(i):
    """one person's scan: the 63 EEG channels after the two filters (names, channels x samples in uV), r with their own place, size, and which channels are used"""
    from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos
    n, x, v, r = export(i); a = v[0]; b = min(a + round(NVOL * TR * FS), x.shape[1]); assert len(v) == NVOL and set(np.diff(v)) == {540}; e = n.index("ECG")
    f0, q0 = float(os.environ.get("UCL_HP", 0.1)), float(os.environ.get("UCL_NOTCH", 25)); X = np.delete(x, e, 0); names = n[:e] + n[e + 1:]
    for f in ([butter(2, f0, btype="high", fs=FS, output="sos")] if f0 else []) + ([tf2sos(*iirnotch(50, q0, fs=FS))] if q0 else []): X = sosfilt(f, X, axis=1, zi=sosfilt_zi(f)[:, None, :] * X[:, :1][None])[0]      # forward only: no sample looks ahead
    X = X[:, a:b]; own, use = fit(band(X), names); q = np.full(len(names), np.nan); q[use] = size(X[use], [c for c, k in zip(names, use) if k]); return names, X, own, q, use & (q >= .1) & (q <= 5), (x[e, a:b], (v - a) / FS, (r[(r >= a) & (r < b)] - a) / FS)


def used(i):
    """rows of the authors' export that are used"""
    n = export(i)[0]; names, _, _, _, use, _ = scan(i); return np.array([n.index(c) for c, k in zip(names, use) if k])


def eeg(i):
    names, X, own, q, use, (ecg, trig, beats) = scan(i); (OUT / "eeg").mkdir(parents=True, exist_ok=True); out = [c for c, k in zip(names, use) if not k]
    np.savez_compressed(OUT / f"eeg/sub-{i}_run-1.npz", eeg=(X[use] * 1e-6).astype(np.float32), ecg=(ecg * 1e-6).astype(np.float32), sfreq=float(FS), channels=np.array([c for c, k in zip(names, use) if k]), trig=trig, rpeaks=beats, dropped=np.array(out, dtype=str))
    o = np.argsort(np.where(use, own, 9))[:3]; return dict(n_trig=len(trig), eeg_s=round(X.shape[1] / FS, 3), not_their_place={c: round(float(r), 2) for c, r, z in zip(names, own, q) if np.isnan(z)}, wild={c: round(float(z), 1) for c, z, k in zip(names, q, use) if not k and z == z},
                                                           lowest_kept={names[k]: round(float(own[k]), 2) for k in o}, median_place=round(float(np.median(own[use])), 3), sizes_kept=[round(float(z), 2) for z in (q[use].min(), q[use].max())], beats=len(beats), bpm=round(60 / float(np.median(np.diff(beats))), 1))


# --------------------------------------------------------------------------------------------------------------- fMRI
def steady(plain, brain):
    """the same rigid EPI-to-T1 call, started from the two brains alone and judged inside the (4 mm wider) brain mask"""
    import ants
    def call(fixed, moving, type_of_transform, **k):
        if type_of_transform != "Rigid": return plain(fixed=fixed, moving=moving, type_of_transform=type_of_transform, **k)
        a = plain(fixed=fixed * brain, moving=moving * ants.get_mask(moving), type_of_transform="Rigid", aff_metric="mattes")["fwdtransforms"][0]
        g = plain(fixed=fixed, moving=moving, type_of_transform="Rigid", aff_metric="mattes", initial_transform=a, mask=ants.iMath(brain, "MD", 4))["fwdtransforms"][0]; return dict(fwdtransforms=[g], invtransforms=[g])
    return call


def fmri(i):
    import ants, nibabel as nib, tempfile, fmri2 as f
    hold = int(os.environ.get("UCL_HOLD", HOLD)); d = SRC / "fMRI" / i; b = nib.load(glob.glob(f"{d}/*mepi_rest*.nii.gz")[0]); x = np.asarray(b.dataobj); assert x.shape == (64, 64, NSLICE, NVOL); t1_p = glob.glob(f"{d}/*fl3D*.nii.gz")[0]
    aff = b.affine.copy(); assert abs(aff[2, 2] - 3) < 1e-6; aff[:3, 2] *= 4 / 3; img = nib.Nifti1Image(x[..., hold:].astype(np.float32), aff); img.header.set_zooms((*img.header.get_zooms()[:3], TR)); W = tempfile.mkdtemp()
    mc, P = f.realign(img, TR, [TR / 2] * NSLICE, W); A = f.atlas(); t1, inv = f.person_t1(f"sub-{i}", t1_p, ants.image_read(A["t1"]))
    ants.registration = steady(ants.registration, ants.apply_transforms(fixed=t1, moving=ants.image_read(A["mask"]), transformlist=inv, whichtoinvert=[True, False], interpolator="nearestNeighbor"))
    (OUT / "qc").mkdir(parents=True, exist_ok=True); (OUT / "fmri").mkdir(exist_ok=True); Y, names, q = f.series(mc, P, f"sub-{i}", t1_p, W, OUT / f"qc/sub-{i}_run-1.npz")
    fd = f.fd_power(P); first = lambda a: np.concatenate([np.repeat(a[:1], hold, 0), a]); Y = first(Y); assert Y.shape == (NVOL, 66) and np.isfinite(Y).all()
    np.savez_compressed(OUT / f"fmri/sub-{i}_run-1.npz", roi=Y.astype(np.float32), roi_names=np.array(names), motion=first(P), fd=np.r_[np.zeros(hold), fd], tr=TR, n_filled=hold, tsnr=q["tsnr"], dice=q["dice"])
    return dict(n_vol=len(Y), mean_fd=round(float(fd.mean()), 3), max_fd=round(float(fd.max()), 2), **q)


# ----------------------------------------------------------------------------------------------- features and targets
def mel(x, trig):
    """log band energy of the 8 x 2 s before every volume, 5 bands (the zero-phase MEL tokens of b9ext._feat3): volume x 2 s bin x channel x band"""
    from scipy.signal import butter, sosfiltfilt
    out = np.full((len(trig), 8, len(x), 5), np.nan, np.float32)
    for b, (lo, hi) in enumerate(b9ext.MEL_BANDS):
        cs = np.c_[np.zeros(len(x)), np.cumsum(sosfiltfilt(butter(4, [lo, hi], btype="band", fs=float(FS), output="sos"), x, axis=1) ** 2, 1)]
        for k, t in enumerate(trig):
            end = int(round(t * FS))
            for j in range(8):
                a0, e0 = end - int(round((j + 1) * 2 * FS)), end - int(round(j * 2 * FS))
                if a0 >= 0: out[k, j, :, b] = np.log1p((cs[:, e0] - cs[:, a0]) / (e0 - a0))
    return out


def feat(i):
    """The same files and keys as ../build/build.py writes for the other sets. cache3: ten feature families and MEL tokens, native channels and the
    26-channel layout (v26_); the targets; Yraw, the seven signals before the low-pass, without which model/fill.py leaves out gap filling and says
    nothing; which channels of the layout were rebuilt. eeg26: the 26 channels. nbfmt: the same and the region table for NeuroBOLT, completed by netfiles.py"""
    import b9feat2, b9lib, mne, pandas as pd
    from retarget import targets
    e = np.load(OUT / f"eeg/sub-{i}_run-1.npz"); f = np.load(OUT / f"fmri/sub-{i}_run-1.npz"); ch = [str(c) for c in e["channels"]]; names = [str(c) for c in f["roi_names"]]; n = NUSE; assert len(f["roi"]) >= n and len(e["trig"]) >= n and e["eeg"].shape[1] >= n * 540
    x = e["eeg"][:, :n * 540].astype(np.float64) * 1e6; nb = int(np.floor(n * TR / .8)); trig = e["trig"][:n]; x26 = b9ext.vu26(x, ch, float(FS)); fam, tok = {}, {}
    for tag, y in (("", x), ("v26_", x26)): fam |= {tag + k: v.astype(np.float32) for k, v in b9feat2.frozen_families(y, float(FS), nb).items()}; tok[tag + "mel_zp"] = mel(y, trig)
    valid = np.isfinite(fam["cf2"]).all(1); low = [c.lower().replace("'", "’") for c in names]; raw7 = f["roi"][:n, [low.index(c) for c in b9lib.ROIS]].astype(np.float32); (OUT / "cache3").mkdir(exist_ok=True); (OUT / "eeg26").mkdir(exist_ok=True)
    np.savez(OUT / f"cache3/sub-{i}-run1.npz", valid=valid, **targets(f["roi"], names, n, TR), Yraw=raw7, roi_names=np.array(names), channels=np.array(ch), rebuilt=np.array([c for c in VU26 if c not in ch], dtype="U8"), **fam, **tok)
    np.savez(OUT / f"eeg26/sub{i}-scan01.npz", eeg=x26.astype(np.float32), trig=trig, sfreq=float(FS), channels=np.array(VU26))
    (OUT / "nbfmt/EEG").mkdir(parents=True, exist_ok=True); (OUT / "nbfmt/fMRI_difumo").mkdir(exist_ok=True); r = mne.io.RawArray(x26 * 1e-6, mne.create_info(VU26, float(FS), "eeg"), verbose="ERROR")
    r.set_annotations(mne.Annotations(onset=trig, duration=np.zeros(n), description=["R149"] * n)); mne.export.export_raw(str(OUT / f"nbfmt/EEG/sub{i}-scan01_eeg.set"), r, fmt="eeglab", overwrite=True, verbose="ERROR")
    pd.DataFrame(f["roi"][:n].astype(float), columns=names).to_pickle(OUT / f"nbfmt/fMRI_difumo/sub{i}-scan01_difumo64_roi.pkl")
    return dict(volumes=n, bins=nb, usable=round(float(np.isfinite(fam["v26_cf2"]).all(1).mean()), 4), usable_native=round(float(valid.mean()), 4))


def go(a):
    stage, i = a; t = time.time(); import shutil, tempfile
    done = {"eeg": f"eeg/sub-{i}_run-1.npz", "fmri": f"fmri/sub-{i}_run-1.npz", "feat": f"cache3/sub-{i}-run1.npz"}[stage]
    if (OUT / done).exists(): return json.dumps({"id": i, "skipped": True})
    os.makedirs(TMP, exist_ok=True); d = tempfile.mkdtemp(dir=TMP); os.environ["TMPDIR"] = d; tempfile.tempdir = d
    try: r = dict(eeg=eeg, fmri=fmri, feat=feat)[stage](i)
    except Exception as e: import traceback; r = {"error": repr(e)[:300], "tb": traceback.format_exc()[-900:]}
    shutil.rmtree(d, ignore_errors=True); return json.dumps({"id": i, **r, "s": round(time.time() - t)}, ensure_ascii=False)


if __name__ == "__main__":
    stage, procs = sys.argv[1], int(sys.argv[2]); ids = sys.argv[3].split(",") if len(sys.argv) > 3 else IDS
    if stage == "fmri": import fmri2; fmri2.atlas()
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for l in pool.imap_unordered(go, [(stage, i) for i in ids]): print(l, flush=True)
    print("STAGE_DONE", stage, flush=True)
