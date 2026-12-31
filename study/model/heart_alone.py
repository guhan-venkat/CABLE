"""The heart alone, a reference without any EEG: CABLE's linear estimator on heart rate and the spread of the beat intervals (heart.py), same people, folds, lags and scoring.

    python heart_alone.py SET OUTDIR PROCS [tv|to] [rate|both]      SET as in cablea.py. Writes OUTDIR/{split}.npz with ens|run and other|run (the same weights with the heart of another person)
Penalty picked by leaving out one training person at a time."""
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.environ.get("SWAP", "/data/code/swap")]
from cablea import *
import heart, swap
LAM = [1., 3., 10., 30., 100., 300., 1000., 3000.]
def job(a):
    set_, val, sp, out, cols = a; p = Path(out) / f"{sp}.npz"
    if p.exists(): return sp, "there"
    runs = runs_of(set_, ["cf2"]); subs = [r["sub"] for r in runs]; nm = [r["run"] for r in runs]; tr, te = splits_of(set_, runs, val)[sp]; use = sorted(set(tr) | set(te)); VR = [vols(r) for r in runs]; HR = {i: heart.rows(runs[i]) for i in use}; Y = [zs(r["Ynb"][FIRST:].astype(np.float64)) for r in runs]
    X = heart.maps(HR, use, tr, VR, cols=cols); P, info = swap.linear(X, Y, subs, tr, te, LAM, .3); far = {i: next(k for k in te[te.index(i) + 1:] + te + tr if subs[k] != subs[i]) for i in te}
    O = {i: np.resize(X[far[i]], X[i].shape) for i in te}; w = np.linalg.lstsq(np.concatenate([X[i] for i in te]), np.concatenate([P[i] for i in te]).astype(float), rcond=None)[0]      # the weights back from their predictions (exact: many more volumes than inputs)
    assert max(float(np.abs(X[i] @ w - P[i]).max()) for i in te) < 1e-3; p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, **{f"ens|{nm[i]}": P[i] for i in te}, **{f"other|{nm[i]}": (O[i] @ w).astype(np.float32) for i in te}); return sp, info
if __name__ == "__main__":
    import multiprocessing as mp
    set_, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); val = sys.argv[4] if len(sys.argv) > 4 else "tv"; cols = (0,) if len(sys.argv) > 5 and sys.argv[5] == "rate" else (0, 1); sps = list(splits_of(set_, runs_of(set_, ["cf2"]), val)); print(set_, val, len(sps), "splits", cols, flush=True)
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(job, [(set_, val, s, out, cols) for s in sps]): print(*x, flush=True)
    print("HEART_ALONE_DONE", flush=True)
