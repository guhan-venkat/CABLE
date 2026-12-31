"""Test A1 of ADDENDUM_outside.md: null.py with r for all 64 regions and the two global signals.   python null_regions.py ARM FITDIR PROCS SHUFFLES       writes FITDIR/R_{fold}.npz
Same weights H, same turns (same random numbers) as null.py, so the seven signals must come out the same."""
import os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "3")
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import scoring as S
def job(a):
    sp, d, nsh = a; o = Path(d) / f"R_{sp}.npz"; t0 = time.time()
    if o.exists(): return sp, 0
    z = np.load(Path(d) / f"H_{sp}.npz"); H = z["H"]; test, train = [str(x) for x in z["test"]], [str(x) for x in z["train"]]; Y = []
    for run, k in zip(train, z["n_train"]): y, names = S.fmri(run); assert len(y) == k; Y.append(y.astype(np.float32))
    T = {run: S.truth(run)[0] for run in {run for rec in test for run in S.truth_of(rec)}}; pairs = [(i, run) for i, rec in enumerate(test) for run in S.truth_of(rec)]
    pred = lambda shift: (H @ np.concatenate([np.roll(y, s, 0) for y, s in zip(Y, shift)])).reshape(len(test), len(S.V), -1); score = lambda P: np.array([S.corr(P[i], T[run]) for i, run in pairs])
    r0 = score(pred([0] * len(Y))); R = np.empty((nsh, *r0.shape), np.float32)
    for s in range(nsh): R[s] = score(pred([int(np.random.default_rng([s, S.crc32(run.encode())]).integers(20, len(y) - 19)) for run, y in zip(train, Y)]))
    t = o.with_suffix(".part.npz"); np.savez(t, r0=r0, r=R, pair_rec=np.array([test[i] for i, _ in pairs]), pair_run=np.array([r for _, r in pairs]), names=np.array(names)); os.replace(t, o); return sp, round(time.time() - t0)
if __name__ == "__main__":
    import multiprocessing as mp
    d, procs, nsh = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(job, [(f"f{k}", d, nsh) for k in range(6)]): print(x, flush=True)
    print("DONE null_regions", flush=True)
