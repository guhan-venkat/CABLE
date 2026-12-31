"""Everything the models read, for the two data sets we clean ourselves, from cleaned EEG and corrected fMRI. EEG and fMRI are written side by side; no relation between them is computed.

    python build.py SET EEG_DIR FMRI_DIR OUT PROCS [FCz]        SET: rest | sleep (ds003768)   oddball (ds000116)
    OLDPYTHON build.py net SET EEG_DIR FMRI_DIR OUT              second step, with NeuroBOLT's own package versions (numpy 1.24, pandas 2.0, mne 1.4.2)

First step:   OUT/cache3/{run}.npz        ten feature families on the native channels and, as v26_*, on the 26-channel layout of the NeuroBOLT data; MEL tokens of both; targets Ynb (scored), Y7, Yall
                                         (0.8 s grid) and Yraw (the seven signals before the 0.15 Hz filter); which channels were rebuilt
              OUT/eeg26/{scan}.npz        the 26-channel EEG itself (float32, uV, 250 Hz) for models that start from raw EEG
Second step:  OUT/nbfmt/EEG/{scan}_eeg.set, OUT/nbfmt/fMRI_difumo/{scan}_difumo64_roi.pkl    what the loaders of NeuroBOLT and UnEBOLT read (six silent auxiliary channels, triggers R149, old pickles)
FCz as sixth argument: the EEG is first given FCz as reference (estimated by the same spherical splines), the reference of the NeuroBOLT data and ds003768. ds000116 comes with a mastoid reference.
OUT must be a new folder for every version of the EEG: files that exist are skipped, never overwritten."""
import json, os, re, sys, time, warnings; warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "2")
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; TR = {"rest": 2.1, "sleep": 2.1, "oddball": 2.0}
AUX = ["EOG1", "EOG2", "EMG1", "EMG2", "EMG3", "ECG"]
def short(set_, stem):
    """sub-01_run-1 or sub-01-run1 -> sub01-scan01; names of ds000116 stay as they are"""
    if set_ == "oddball": return stem
    s, r = re.match(r"sub-(\d+)[-_]run-?(\d+)", stem).groups(); return f"sub{int(s):02d}-scan{int(r):02d}"
def runs(set_, eeg, fmri):
    E = {short(set_, p.stem): p for p in sorted(Path(eeg).glob("*.npz"))}; F = {short(set_, p.stem): p for p in sorted(Path(fmri).glob("*.npz"))}; return [(n, E[n], F[n]) for n in sorted(set(E) & set(F))], sorted(set(E) ^ set(F))
def fcz(x, chans, sf):
    """potential against FCz, FCz itself estimated from all electrodes by spherical splines (MNE), then left out again"""
    import mne
    assert "FCz" not in chans; raw = mne.io.RawArray(np.vstack([x, np.zeros((1, x.shape[1]))]), mne.create_info(chans + ["FCz"], sf, "eeg"), verbose="ERROR"); raw.set_montage(mne.channels.make_standard_montage("standard_1005"), verbose="ERROR"); raw.info["bads"] = ["FCz"]; raw.interpolate_bads(reset_bads=True, verbose="ERROR"); return x - raw.get_data(picks=["FCz"])
def one(a):
    set_, n, pe, pf, out, ref = a; t0 = time.time(); o = Path(out) / "cache3" / f"{n}.npz"
    if o.exists(): return json.dumps(dict(run=n, skipped=True))
    try:
        import b9feat2, b9ext, b9lib; from ucl import mel; from retarget import targets
        e, f = np.load(pe), np.load(pf); sf = float(e["sfreq"]); assert sf == 250; ch = [str(c) for c in e["channels"]]; x = e["eeg"].astype(np.float64) * 1e6; x = fcz(x, ch, sf) if ref else x; tr = TR[set_]
        trig = np.asarray(e["trig"], float); names = [str(c) for c in f["roi_names"]]; nv = min(len(trig), len(f["roi"]), int((x.shape[1] + 1) // (tr * sf))); assert nv >= 100 and np.abs(np.diff(trig[:nv]) - tr).max() < .01, (nv, len(trig), len(f["roi"]), x.shape)      # EEG that stops early (four sleep runs of sub-16): the first nv volumes are kept
        nb = int(np.floor(nv * tr / .8)); x26 = b9ext.vu26(x, ch, sf); fam = {}
        for tag, y in (("", x), ("v26_", x26)): fam |= {tag + k: v.astype(np.float32) for k, v in b9feat2.frozen_families(y, sf, nb).items()}; fam[tag + "mel_zp"] = mel(y, trig[:nv])
        T = targets(f["roi"], names, nv, tr); low = [q.lower().replace("'", "’") for q in names]; i7 = [low.index(r) for r in b9lib.ROIS]; T["Yraw"] = f["roi"][:nv, i7].astype(np.float32); ok = np.isfinite(fam["v26_cf2"]).all(1)
        for p in ("cache3", "eeg26"): (Path(out) / p).mkdir(parents=True, exist_ok=True)
        np.savez(Path(out) / "eeg26" / f"{n}.npz", eeg=x26.astype(np.float32), trig=trig[:nv], sfreq=sf, channels=np.array(b9ext.VU26))
        t = o.with_suffix(f".{os.getpid()}.tmp.npz"); np.savez(t, valid=np.isfinite(fam["cf2"]).all(1), roi_names=np.array(names), channels=np.array(ch), rebuilt=np.array(e["bad"] if "bad" in e.files else [], dtype="U8"), **T, **fam); os.replace(t, o)
        return json.dumps(dict(run=n, volumes=nv, of=len(f["roi"]), rows=nb, usable=round(float(ok.mean()), 4), rebuilt=[str(b) for b in e["bad"]] if "bad" in e.files else None, eeg_sd=round(float(np.median(x26.std(1))), 1), s=round(time.time() - t0)))
    except Exception as ex: import traceback; return json.dumps(dict(run=n, error=repr(ex)[:300], tb=traceback.format_exc()[-600:]))
def net(set_, eeg, fmri, out):
    import mne, pandas as pd
    assert np.__version__ < "2" and pd.__version__ < "3", "NeuroBOLT's old numpy and pandas needed"; O = Path(out) / "nbfmt"; (O / "EEG").mkdir(parents=True, exist_ok=True); (O / "fMRI_difumo").mkdir(exist_ok=True); F = {n: p for n, _, p in runs(set_, eeg, fmri)[0]}
    for p in sorted((Path(out) / "eeg26").glob("*.npz")):
        n = p.stem; q = O / "EEG" / f"{n}_eeg.set"
        if q.exists(): continue
        z = np.load(p); nv = len(z["trig"]); raw = mne.io.RawArray(np.vstack([z["eeg"].astype(float) * 1e-6, np.zeros((6, z["eeg"].shape[1]))]), mne.create_info([str(c) for c in z["channels"]] + AUX, float(z["sfreq"]), "eeg"), verbose="ERROR")
        raw.set_annotations(mne.Annotations(onset=z["trig"], duration=np.zeros(nv), description=["R149"] * nv)); f = np.load(F[n]); pd.DataFrame(f["roi"][:nv].astype(float), columns=[str(c) for c in f["roi_names"]]).to_pickle(O / f"fMRI_difumo/{n}_difumo64_roi.pkl")
        t = q.with_name(f"{n}.tmp.set"); mne.export.export_raw(str(t), raw, fmt="eeglab", overwrite=True, verbose="ERROR"); t.replace(q); print(n, nv, flush=True)
    print("NET_DONE", len(list((O / "EEG").glob("*_eeg.set"))))
if __name__ == "__main__":
    if sys.argv[1] == "net": net(*sys.argv[2:6]); sys.exit()
    sys.path[:0] = [str(HERE.parent / p) for p in ("fair/stub", "fmri", "ucl")]; sys.path.append(os.environ.get("BRIDGE009", str(HERE.parents[1] / "experiments/bridge009")))      # last: a file named inspect.py in that folder would hide Python's own
    import multiprocessing as mp
    set_, eeg, fmri, out, procs = sys.argv[1:6]; ref = len(sys.argv) > 6 and sys.argv[6] == "FCz"; J, odd = runs(set_, eeg, fmri); print(set_, len(J), "runs; only EEG or only fMRI:", odd, "| reference FCz" if ref else "", flush=True)
    with mp.get_context("spawn").Pool(int(procs), maxtasksperchild=4) as pool:
        for i, l in enumerate(pool.imap_unordered(one, [(set_, *j, out, ref) for j in J]), 1): print(f"{i}/{len(J)}", l, flush=True)
    lost = [j[0] for j in J if not (Path(out) / "cache3" / f"{j[0]}.npz").exists()]; print("SET_DONE" if not lost else "MISSING FILES", set_, lost); sys.exit(bool(lost))
