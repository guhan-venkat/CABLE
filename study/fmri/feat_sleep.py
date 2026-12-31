"""Features of the ds003768 sleep runs: the ten frozen families and the MEL tokens on the 26-channel layout, same functions as for the rest runs.
    python feat_sleep.py PROCS        reads /data/sleep/eeg, FMRI2/sleep     writes /data/evidence2/bridge009/sleep/cache3/{sub-XX-runN}.npz (keys v26_*, Ynb, Y7, Yall, valid)
EEG features do not wait for the fMRI: they are saved first (part file) and the targets are added when the fMRI of that run exists."""
import json, os, sys, time; from pathlib import Path
import numpy as np
sys.path[:0] = ["/data/code/sleep", "/data/code/bridge009", "/data/code/fmri"]
EEG = Path("/data/sleep/eeg"); OUT = Path("/data/evidence2/bridge009/sleep/cache3"); PART = Path("/data/sleep/feat26"); FM = Path("/data/fmri2/sleep")
def one(p):
    t0 = time.time(); p = Path(p); n = p.stem.replace("_run-", "-run"); part = PART / f"{n}.npz"; out = OUT / f"{n}.npz"
    try:
        if not part.exists():
            import b9feat2; from sleep768 import vu26, MEL_BANDS; from scipy.signal import butter, sosfiltfilt
            e = np.load(p); sf = float(e["sfreq"]); x = vu26(e["eeg"].astype(np.float64) * 1e6, [str(c) for c in e["channels"]], sf); trig = e["trig"]; n_tr = len(trig); nb = int(np.floor(n_tr * 2.1 / .8)); o = {f"v26_{k}": v.astype(np.float32) for k, v in b9feat2.frozen_families(x, sf, nb).items()}
            cube = np.full((n_tr, 8, 26, 5), np.nan, np.float32)
            for b, (lo, hi) in enumerate(MEL_BANDS):
                q = sosfiltfilt(butter(4, [lo, hi], btype="band", fs=sf, output="sos"), x, axis=1) ** 2; cs = np.c_[np.zeros(26), np.cumsum(q, 1)]
                for k, t in enumerate(trig):
                    end = int(round(t * sf))
                    for j in range(8):
                        a0, e0 = end - int(round((j + 1) * 2 * sf)), end - int(round(j * 2 * sf))
                        if a0 >= 0: cube[k, j, :, b] = np.log1p((cs[:, e0] - cs[:, a0]) / (e0 - a0))
            PART.mkdir(parents=True, exist_ok=True); np.savez(f"{part}.tmp.npz", v26_mel_zp=cube, n_tr=n_tr, **o); os.replace(f"{part}.tmp.npz", part)
        f = FM / f"{n}.npz"
        if f.exists() and not out.exists():
            from retarget import targets
            z = np.load(part); r = np.load(f); n_tr = min(len(r["roi"]), int(z["n_tr"])); nb = int(np.floor(n_tr * 2.1 / .8)); T = targets(r["roi"], r["roi_names"], n_tr, 2.1); g = {k: z[k][:n_tr if k.endswith("mel_zp") else nb] for k in z.files if k != "n_tr"}; assert len(T["Y7"]) == len(g["v26_cf2"]), (len(T["Y7"]), len(g["v26_cf2"]))
            OUT.mkdir(parents=True, exist_ok=True); np.savez(f"{out}.tmp.npz", valid=np.isfinite(g["v26_cf2"]).all(1), **g, **T); os.replace(f"{out}.tmp.npz", out); return json.dumps(dict(run=n, done=True, s=round(time.time() - t0)))
        return json.dumps(dict(run=n, eeg_part=True, s=round(time.time() - t0)))
    except Exception as ex: import traceback; return json.dumps(dict(run=n, error=repr(ex)[:300], tb=traceback.format_exc()[-500:]))
if __name__ == "__main__":
    import multiprocessing as mp
    P = sorted(EEG.glob("*.npz"))
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=8) as pool:
        for i, l in enumerate(pool.imap_unordered(one, P), 1): print(f"{i}/{len(P)}", l, flush=True)
    print("SET_DONE")
