"""A model of everything recorded from the body and nothing from the scalp EEG (Part V, V1): CABLE's estimator on the 0.8 s courses of heart rate, the spread of the beat intervals, displacement, breathing, pupil and
closed eyes, muscle and eye channels, wire loops, whatever the set has. It checks takeout.py: once those signals are regressed out, this model has to fall to zero.

    python bodymodels.py SET OUTDIR PROCS [tv|to]      Env as in takeout.py. Writes OUTDIR/{split}.npz with ens|run, the layout of heart_alone.py
A signal that a scan does not have counts as constant. Penalty picked by leaving out one training person at a time."""
import os, sys; from pathlib import Path
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model30"), os.environ.get("SWAP", "/data/code/swap"), os.path.dirname(os.path.abspath(__file__))]
from cablea import *
import heart, swap, takeout
LAM = [1., 3., 10., 30., 100., 300., 1000., 3000., 10000.]; PARTS = dict(heart=2, move=1, breath=2, eye=2, emg=10, loops=4)
def grid(r):
    """0.8 s bins x signals, in the order of PARTS; what is missing stays 0. Values are the ones known at the end of a bin"""
    n = len(r["valid"]); b = (np.arange(n) + 1) * .8; C = takeout.signals(r); out = []
    for k, m in PARTS.items():
        x = np.zeros((n, m))
        for j, (t, v) in enumerate(C.get(k, [])): i = np.searchsorted(t, b + 1e-6, side="right") - 1; x[:, j] = np.asarray(v, float)[np.clip(i, 0, len(v) - 1)]
        out.append(x)
    return np.concatenate(out, 1)
def job(a):
    set_, val, sp, out = a; p = Path(out) / f"{sp}.npz"
    if p.exists(): return sp, "there"
    runs = runs_of(set_, ["cf2"]); subs = [r["sub"] for r in runs]; nm = [r["run"] for r in runs]; tr, te = splits_of(set_, runs, val)[sp]; use = sorted(set(tr) | set(te)); VR = [vols(r) for r in runs]; G = {i: grid(runs[i]) for i in use}; keep = [j for j in range(next(iter(G.values())).shape[1]) if any(G[i][:, j].std() > 0 for i in tr)]
    Y = [zs(r["Ynb"][FIRST:].astype(np.float64)) for r in runs]; X = heart.maps(G, use, tr, VR, cols=keep); P, info = swap.linear(X, Y, subs, tr, te, LAM, .3); p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, **{f"ens|{nm[i]}": P[i] for i in te}); return sp, len(keep), "signals", info
if __name__ == "__main__":
    import multiprocessing as mp
    set_, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); val = sys.argv[4] if len(sys.argv) > 4 else "to"; sps = list(splits_of(set_, runs_of(set_, ["cf2"]), val)); print(set_, val, len(sps), "splits", flush=True)
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(job, [(set_, val, s, out) for s in sps]): print(*x, flush=True)
    print("BODYMODELS_DONE", flush=True)
