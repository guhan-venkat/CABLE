"""Put the corrected fMRI targets into copies of the feature caches. EEG features are copied unchanged.
    python retarget.py SET PROCS       SET: rest | sleep | oddball     reads  EV/{old cache3}, FMRI/{set}/{run}.npz    writes  EV2/{same place}/cache3 and EV2/targets/{set}/{run}.npz
Target formulas are those of the registered scripts: Ynb = 5th-order zero-phase low-pass at 0.15 Hz on volumes, 95% quantile scaling; Y7 = the 0.8 s grid version used for fitting."""
import json, os, sys; from pathlib import Path
import numpy as np
sys.path.insert(0, "/data/code/bridge009")
EV = Path("/data/evidence/bridge009"); EV2 = Path("/data/evidence2/bridge009"); FM = Path(os.environ.get("FMRI2_OUT", "/data/evidence2/fmri2")); PLACE = {"rest": "ds003768", "oddball": "ds000116", "sleep": "sleep"}; TRS = {"rest": 2.1, "sleep": 2.1, "oddball": 2.0}
def targets(roi, names, n_tr, tr):
    import b9lib
    from scipy.signal import butter, filtfilt
    nb = int(np.floor(n_tr * tr / .8)); R = roi[:n_tr].astype(float); c = (np.arange(nb) + .5) * .8; Yb = np.stack([np.interp(c, np.arange(n_tr) * tr, R[:, j], left=np.nan, right=np.nan) for j in range(R.shape[1])], 1); Y = b9lib.target_lp(Yb)
    low = [str(n).lower().replace("'", "’") for n in names]; i7 = [low.index(r) for r in b9lib.ROIS]; b, a = butter(N=5, Wn=.15 / (.5 / tr), btype="low"); T = filtfilt(b, a, R[:, i7].T, axis=1); T = T - T.mean(1, keepdims=True); T = (T / (np.quantile(np.abs(T), .95, axis=1, keepdims=True) + 1e-8)).T
    return dict(Y7=Y[:, i7].astype(np.float32), Yall=Y.astype(np.float32), Ynb=T.astype(np.float32))
def one(a):
    set_, p = a; z = np.load(p, allow_pickle=False); f = np.load(FM / set_ / p.name); n = len(z["Ynb"]); new = targets(f["roi"], f["roi_names"], n, TRS[set_]); assert new["Ynb"].shape == z["Ynb"].shape and new["Y7"].shape == z["Y7"].shape, (p.name, new["Ynb"].shape, z["Ynb"].shape, new["Y7"].shape, z["Y7"].shape)
    o = EV2 / PLACE[set_] / "cache3" / p.name; o.parent.mkdir(parents=True, exist_ok=True); np.savez(o, **{k: z[k] for k in z.files if k not in new}, **new); t = EV2 / "targets" / set_ / p.name; t.parent.mkdir(parents=True, exist_ok=True); np.savez(t, roi=f["roi"][:n], roi_names=f["roi_names"], motion=f["motion"][:n], fd=f["fd"][:n], **new)
    return json.dumps(dict(run=p.stem, r_old_new=[round(float(np.corrcoef(z["Ynb"][12:, j], new["Ynb"][12:, j])[0, 1]), 3) for j in range(7)], mean_fd=round(float(f["fd"].mean()), 3), max_fd=round(float(f["fd"].max()), 2)))
if __name__ == "__main__":
    import multiprocessing as mp
    set_ = sys.argv[1]; P = sorted((EV / PLACE[set_] / "cache3").glob("*.npz")); P = [p for p in P if (FM / set_ / p.name).exists()]
    with mp.get_context("spawn").Pool(int(sys.argv[2])) as pool:
        for l in pool.imap_unordered(one, [(set_, p) for p in P]): print(l, flush=True)
    print("SET_DONE", set_, len(P))
