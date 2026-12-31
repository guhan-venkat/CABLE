"""Morlet energies of the UCL scans, made by ../fair/simple.py (16 s windows, one process), and one NeuroBOLT scan computed again to compare with the stored folder.
    EVIDENCE=/data/lodo/ev MORLET=/data/newsites/morlet OMP_NUM_THREADS=1 python morlet_ucl.py SPLITS_DIR"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simple
if __name__ == "__main__":
    t = time.time(); S = sorted(sum(json.load(open(f"{sys.argv[1]}/ucl_cache.json"))["ucl|all"].values(), [])); assert len(S) == 16
    g = simple.morlet(*simple.eeg200("nb", "sub07-scan02")); s = np.load("/data/bench/morlet/nb/sub07-scan02.npz")["g"]; ok = np.isfinite(s).all(1)
    print("NeuroBOLT sub07-scan02 again: same shape", g.shape == s.shape, "largest difference", float(np.nanmax(np.abs(g - s))), "volumes with energies", int(ok.sum()), "first", int(np.argmax(ok)), f"{time.time()-t:.0f} s", flush=True)
    simple.cache("ucl", S, procs=1)
    for n in S[:2] + S[-1:]:
        z = np.load(simple.CACHE / "ucl" / f"{n}.npz")["g"]; ok = np.isfinite(z).all(1); print(n, z.shape, "first full volume", int(np.argmax(ok)), "volumes", int(ok.sum()), "mean energy", round(float(np.nanmean(z)), 3), flush=True)
    print("MORLET_DONE", f"{time.time()-t:.0f} s")
