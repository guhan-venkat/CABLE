"""Part Y: models trained on six regions from which the global signal has been regressed out, on their own input.
    python six_own.py cable  SET OUT PROCS [to]     the twelve members of CABLE with the alertness term (cablea.py)
    python six_own.py morlet SET OUT PROCS          linear model and one hidden layer on Morlet energies (cells morlet:est and morlet:mlp of ../swap/swap.py)
MODEL, SWAP, EVIDENCE, FOLDS, MORLET as for those programs. The targets are those of V7: regression over the scored volumes of the scan, the six regions only."""
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.environ.get("SWAP", "/data/code/swap"), os.environ.get("MODEL", "/data/code/model31")]
import inspect, numpy as np, cablea as C, swap
RUNS = C.runs_of
def six(set_, fams):
    out = RUNS(set_, fams)
    for r in out: y = r["Ynb"].astype(float); g = np.c_[np.ones(len(y)), y[:, 6]]; b = np.linalg.lstsq(g[C.FIRST:], y[C.FIRST:, :6], rcond=None)[0]; r["Ynb"], r["Yraw"] = y[:, :6] - g @ b, None
    return out
C.runs_of = swap.runs_of = six
src = inspect.getsource(swap.network); assert src.count(", 7)") == 2; exec(compile(src.replace(", 7)", ", 6)"), "network6", "exec"), swap.__dict__)
if __name__ == "__main__":
    import multiprocessing as mp, time; from pathlib import Path
    what, set_, out, procs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); t = time.time(); runs = six(set_, ["cf2"]); val = "to"; sps = list(C.splits_of(set_, runs, val)); print(what, set_, len(runs), "runs", len(sps), "splits", flush=True)
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        if what == "morlet":
            for x in pool.imap_unordered(swap.job, [(set_, "morlet", [s], ["morlet:est", "morlet:mlp"], out) for s in sps]): print(x, flush=True)
        else:
            Y = {r["run"]: C.zs(r["Ynb"][C.FIRST:].astype(np.float64)) for r in runs}; k = 4 if len(sps) > 12 else 2; chunks = [sps[i::k] for i in range(k)]
            for x in pool.imap_unordered(C.member_job, [(set_, val, m, c, out) for c in chunks for m in C.ALL]): print(x, flush=True)
            for x in pool.imap_unordered(C.combine, [(set_, val, s, C.ALL, out, Y) for s in sps]): print("picked", *x, flush=True)
    print(f"SIX_DONE {what} {set_} {time.time() - t:.0f}s")
