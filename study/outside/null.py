"""All 64 regions, and the null of models that learned nothing true.   python null.py ARM FITDIR PROCS SHUFFLES
Uses the weights H of `out_model.py smooth` (prediction = H @ training fMRI). For every shuffle the fMRI of every training run is turned against its EEG by an own random number of volumes (at least 20 from either
end, the same for all regions), so the training fMRI keeps its course, its rhythm and its map, and only the link to the EEG is broken. Everything else stays: people, folds, setting, EEG to predict.
Writes FITDIR/N_{fold}.npz: P (recordings x volumes x signals, real training fMRI), r (shuffles x pairs x seven signals), size (shuffles x recordings x signals: slope on the stimulus course)."""
import json, os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "3")
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import scoring as S
def job(a):
    sp, d, nsh = a; o = Path(d) / f"N_{sp}.npz"; t0 = time.time()
    if o.exists(): return sp, 0
    z = np.load(Path(d) / f"H_{sp}.npz"); H = z["H"]; test, train, n = [str(x) for x in z["test"]], [str(x) for x in z["train"]], z["n_train"]; Y = []
    for run, k in zip(train, n):
        y, names = S.fmri(run); assert len(y) == k, (run, len(y), k); Y.append(y.astype(np.float32))
    i7 = S.seven(names); nv = len(S.V); assert len(H) == nv * len(test); T = {}
    for rec in test:
        for run in S.truth_of(rec):
            if run not in T: T[run] = S.truth(run)[0][:, i7]
    pairs = [(i, run) for i, rec in enumerate(test) for run in S.truth_of(rec)]; st = np.stack([S.stim(S.person(rec)) for rec in test])
    def pred(shift): return (H @ np.concatenate([np.roll(y, s, 0) for y, s in zip(Y, shift)])).reshape(len(test), nv, -1)
    def size(P): return np.einsum("rvc,rv->rc", P - P.mean(1, keepdims=True), st) / nv
    def score(P): return np.array([S.corr(P[i][:, i7], T[run]) for i, run in pairs])
    P = pred([0] * len(Y)); R, Z = np.empty((nsh, len(pairs), 7), np.float32), np.empty((nsh, len(test), P.shape[2]), np.float32)
    for s in range(nsh):
        q = pred([int(np.random.default_rng([s, S.crc32(run.encode())]).integers(20, len(y) - 19)) for run, y in zip(train, Y)]); R[s], Z[s] = score(q), size(q)
    t = o.with_suffix(".part.npz"); np.savez(t, P=P.astype(np.float32), size0=size(P), r0=score(P), r=R, size=Z, test=np.array(test), pair_rec=np.array([test[i] for i, _ in pairs]), pair_run=np.array([r for _, r in pairs]), names=np.array(names)); os.replace(t, o); return sp, round(time.time() - t0)
if __name__ == "__main__":
    import multiprocessing as mp
    d, procs, nsh = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); assert sys.argv[1] in d
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(job, [(f"f{k}", d, nsh) for k in range(6)]): print(x, flush=True)
    print("DONE null", flush=True)
