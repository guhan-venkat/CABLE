"""Features of the checkerboard EEG for the model, with NaN in place of the fMRI.   python out_feat.py PROCS [regex of names]
Kinds: out (outside the scanner), off (inside, scanner off), on (during fMRI, the colleague's cleaned EEG).    Names: nat04-scan1-out etc.
Two versions of every recording:  /data/outside/cache3/{name}.npz as it is,  /data/outside/cache3n/{name}.npz after narrow zero-phase notches at 12, 24, 36 and 48 Hz (1 Hz wide), which take out the flicker response only.
Layout, families and prefix are those of nat_feat.py: b9ext.vu26 (26 channels) and b9feat2.frozen_families, both unchanged. No fMRI is read here."""
import json, os, re, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); warnings.filterwarnings("ignore"); sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy.signal import iirnotch, filtfilt
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "lib")]
D = Path("/data/outside"); NV, TR = 98, 2.1; NB = int(np.floor(NV * TR / .8)); FL = (12., 24., 36., 48.)
def noflicker(y):
    for f in FL: y = filtfilt(*iirnotch(f, f / 1., fs=250), y, axis=-1)
    return y
def jobs():
    J = [(f.stem, str(f), v) for f in sorted((D / "eeg").glob("nat*.npz")) if ".part" not in f.name for v in ("", "n")]
    return J + [(f.stem.replace("-checker", "-on"), str(f), v) for f in sorted(Path("/data/nat/eeg").glob("nat*-checker.npz")) for v in ("", "n")]
def one(j):
    n, f, v = j; o = D / f"cache3{v}/{n}.npz"; t0 = time.time()
    if o.exists(): return json.dumps(dict(id=n, v=v, skipped=True))
    try:
        import b9ext, b9feat2
        e = np.load(f); y = e["eeg"].astype(np.float64) * 1e6; assert np.allclose(e["trig"][:NV], np.arange(NV) * TR, atol=1e-3) and y.shape[1] >= NV * 525 - 15, (y.shape, len(e["trig"])); y = y[:, :NV * 525]      # one inside run has 102 volumes
        if v: y = noflicker(y)
        x = b9ext.vu26(y, [str(c) for c in e["channels"]], 250.); fam = {"v26_" + k: q.astype(np.float32) for k, q in b9feat2.frozen_families(x, 250., NB).items()}; ok = np.isfinite(fam["v26_cf2"]).all(1)
        o.parent.mkdir(parents=True, exist_ok=True); t = f"{o}.part.npz"; np.savez(t, valid=ok, Ynb=np.full((NV, 7), np.nan, np.float32), channels=np.array(b9ext.VU26), **fam); os.replace(t, o)
        return json.dumps(dict(id=n, v=v, bins=NB, usable=round(float(ok.mean()), 4), s=round(time.time() - t0)))
    except Exception as e: import traceback; return json.dumps(dict(id=n, v=v, error=repr(e)[:300], tb=traceback.format_exc()[-900:]))
if __name__ == "__main__":
    import multiprocessing as mp
    J = [j for j in jobs() if len(sys.argv) < 3 or re.search(sys.argv[2], j[0])]
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=8) as pool:
        for i, l in enumerate(pool.imap_unordered(one, J), 1): print(f"{i}/{len(J)}", l, flush=True)
    print("STAGE_DONE out_feat", flush=True)
