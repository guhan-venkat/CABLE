"""../swap/swap.py with other features or targets for the same cells (Part V): LEVEL=1 the features without whitening (arm `level` of arms.py), SIX=1 training on six regions without the global signal.
    LEVEL=1 python swap_level.py SET OUTDIR PROCS all maps:est,maps:mlp"""
import os, runpy, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.environ.get("SWAP", "/data/code/swap")]
import numpy as np, arms, swap, cablea as C
def runs(set_, fams):
    out = arms.RUNS(set_, fams) if fams == ["cf2"] or not os.environ.get("LEVEL") else arms.load(set_, "level")
    for r in out:
        if "x1" in r: r["fa_cf2"], r["rc_cc7_2"] = r.pop("x1"), r.pop("x2")
        if os.environ.get("SIX"):
            y = r["Ynb"].astype(float); g = np.c_[np.ones(len(y)), y[:, 6]]; b = np.linalg.lstsq(g[C.FIRST:], y[C.FIRST:, :6], rcond=None)[0]; r["Ynb"] = y[:, :6] - g @ b; r["Yraw"] = None
    return out
swap.runs_of = runs
if os.environ.get("SIX"):                                                       # six outputs in the network with one hidden layer
    import inspect; src = inspect.getsource(swap.network); assert src.count(", 7)") == 2; exec(compile(src.replace(", 7)", ", 6)"), "network6", "exec"), swap.__dict__)
if __name__ == "__main__":
    import multiprocessing as mp, time; from pathlib import Path
    set_, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); cells = sys.argv[5].split(","); sps = list(C.splits_of(set_, arms.RUNS(set_, ["cf2"]), "to")); k = procs; print(set_, len(sps), "splits", cells, flush=True); t = time.time()
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(swap.job, [(set_, "maps", c, cells, out) for c in [sps[j::k] for j in range(k)] if c]): print(x, flush=True)
    print(f"SWAP_DONE {set_} {time.time()-t:.0f}s")
