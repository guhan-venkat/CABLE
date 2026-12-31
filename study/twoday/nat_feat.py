"""NATVIEW features and targets, side by side, compared with nothing.   python nat_feat.py PROCS [regex of run names]
reads /data/nat/eeg/{run}.npz and /data/nat/fmri/{run}.npz, writes /data/nat/cache3/{run}.npz in the layout that cablea.ext reads

Features: b9ext.vu26 (26-channel layout; FT9 and FT10 are not on this cap and come from spherical splines over the 61 channels) and b9feat2.frozen_families, unchanged.
Targets: retarget.targets, unchanged (0.15 Hz low-pass on volumes, Ynb; 0.8 s grid, Y7)."""
import json, os, re, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]; sys.path += [str(HERE.parent / "fmri"), str(HERE.parent / "fair/stub"), str(HERE.parents[1] / "experiments/bridge009")]
import runs as N
D = Path("/data/nat"); OUT = D / os.environ.get("NAT_CACHE", "cache3")
def one(r):
    n0, o, t0 = r["run"], OUT / f"{r['run']}.npz", time.time()
    if o.exists(): return json.dumps(dict(id=n0, skipped=True))
    try:
        import b9ext, b9feat2, retarget
        e, f = np.load(D / f"eeg/{n0}.npz"), np.load(D / f"fmri/{n0}.npz"); names = [str(c) for c in f["roi_names"]]; n = min(len(f["roi"]), len(e["trig"])); assert np.allclose(e["trig"], np.arange(len(e["trig"])) * 2.1, atol=1e-3) and e["eeg"].shape[1] >= n * 525 - 15
        x = b9ext.vu26(e["eeg"].astype(np.float64) * 1e6, [str(c) for c in e["channels"]], 250.); nb = int(np.floor(n * 2.1 / .8)); fam = {"v26_" + k: v.astype(np.float32) for k, v in b9feat2.frozen_families(x, 250., nb).items()}; ok = np.isfinite(fam["v26_cf2"]).all(1)
        OUT.mkdir(parents=True, exist_ok=True); t = f"{o}.part.npz"; np.savez(t, valid=ok, **retarget.targets(f["roi"], names, n, 2.1), roi_names=np.array(names), channels=np.array(b9ext.VU26), **fam); os.replace(t, o)
        return json.dumps(dict(id=n0, volumes=n, bins=nb, usable=round(float(ok.mean()), 4), mean_fd=round(float(f["fd"].mean()), 3), max_fd=round(float(f["fd"].max()), 2), s=round(time.time() - t0)))
    except Exception as e: import traceback; return json.dumps(dict(id=n0, error=repr(e)[:300], tb=traceback.format_exc()[-900:]))
if __name__ == "__main__":
    import multiprocessing as mp
    R = [r for r in N.runs() if (len(sys.argv) < 3 or re.search(sys.argv[2], r["run"])) and (D / f"eeg/{r['run']}.npz").exists() and (D / f"fmri/{r['run']}.npz").exists()]
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=8) as pool:
        for i, l in enumerate(pool.imap_unordered(one, R), 1): print(f"{i}/{len(R)}", l, flush=True)
    print("STAGE_DONE feat", flush=True)
