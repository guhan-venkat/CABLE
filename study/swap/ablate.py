"""One ingredient at a time out of CABLE's first member (fine aligned spectra + recentred band covariances), everything else unchanged.
    python ablate.py SET OUTDIR PROCS [variants: all or a,b,c] [splits: all or a,b,c] [val: tv|to]
base     the first member alone, with alertness                  nostate  comes with every variant (keys nostate|run): the same without alertness
noalign  neither spectra nor covariances aligned (cf2 + cc7_2)   bands5   the 22 bins of 2 Hz averaged into 5 classical bands (1-4, 4-8, 8-13, 13-30, 30-45 Hz)
nocov    aligned spectra only                                    nospec   band covariances only
lag16, lag8   16 or 8 s of EEG instead of 24                     rough    lags without smoothing
nodev    no own deviation for the training people (rho = 0)      k160     160 components instead of 40
popscale component scores scaled by the training people only, not by the person's own past
above9, above13   only EEG above 9 Hz (covariances: above 10 Hz) or above 13 Hz, where little of the heartbeat artifact is left; read the key nostate, because the alertness term uses 3-7 Hz
below13          only EEG below 13 Hz, where facial muscles add little; key nostate as well
Uses cablea.py as it is: only its settings, the list of feature families or the spectra are replaced before a run. Writes OUTDIR/{variant}/{split}.npz in cablea.py's layout (score with ../model/score.py or ../model/versus.py)."""
import os, sys, time; from pathlib import Path
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model14")]
import cablea as C
import numpy as np
VAR = dict(base={}, noalign=dict(fams=["cf2", "cc7_2"]), bands5=dict(bands=True), nocov=dict(fams=["fa_cf2"]), nospec=dict(fams=["rc_cc7_2"]), lag16=dict(L=20), lag8=dict(L=10), rough=dict(lagsd=1e-3), nodev=dict(rho=0.), k160=dict(K=160), popscale=dict(n0=1e9), above9=dict(above=(4, 3)), above13=dict(above=(6, 4)), below13=dict(below=(6, 4)))
EDGES = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]; BINS = np.arange(1, 45, 2) + 1.                                    # centres of the 22 bins
def patch(v):
    v = dict(VAR[v]); m = dict(C.MEM["m01"]); m.update(fams=v.pop("fams", m["fams"])); C.MEM = {**C.MEM, "m01": m}
    if v.pop("bands", False):
        plain, B = C.b9lib.featurize, [np.flatnonzero((BINS >= a) & (BINS < b)) for a, b in EDGES]; assert sorted(np.concatenate(B)) == list(range(22)), B
        def five(run, cfg): x = run["fa_cf2"].reshape(len(run["fa_cf2"]), 26, 22); return plain(dict(run, fa_cf2=np.stack([x[:, :, b].mean(2) for b in B], 2).reshape(len(x), -1)), cfg)
        C.b9lib.featurize = five
    cut = v.pop("above", None)
    if cut:                                                                          # first kept bin of the 22 (1-3, 3-5, ... 43-45 Hz) and of the 7 covariance bands (1, 4, 8, 10, 13, 20, 30, 45 Hz)
        whole = C.b9lib.featurize
        def high(run, cfg): a, b = run["fa_cf2"], run["rc_cc7_2"]; return whole(dict(run, fa_cf2=a.reshape(len(a), 26, 22)[:, :, cut[0]:].reshape(len(a), -1), rc_cc7_2=b.reshape(len(b), -1, 7)[:, :, cut[1]:].reshape(len(b), -1)), cfg)
        C.b9lib.featurize = high
    cut = v.pop("below", None)
    if cut:                                                                          # number of kept bins and of kept covariance bands, counted from the lowest
        full = C.b9lib.featurize
        def low(run, cfg): a, b = run["fa_cf2"], run["rc_cc7_2"]; return full(dict(run, fa_cf2=a.reshape(len(a), 26, 22)[:, :, :cut[0]].reshape(len(a), -1), rc_cc7_2=b.reshape(len(b), -1, 7)[:, :, :cut[1]].reshape(len(b), -1)), cfg)
        C.b9lib.featurize = low
    C.CFG.update(v)
def job(a): patch(a[0]); return (a[0],) + C.member_job(a[1:])
if __name__ == "__main__":
    import multiprocessing as mp
    set_, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); arg = lambda i: None if len(sys.argv) <= i or sys.argv[i] == "all" else sys.argv[i].split(","); vs = arg(4) or list(VAR); only = arg(5); val = sys.argv[6] if len(sys.argv) > 6 else "to"; t = time.time()
    runs = C.runs_of(set_, ["cf2"]); sps = [s for s in C.splits_of(set_, runs, val) if not only or s in only]; Y = {r["run"]: C.zs(r["Ynb"][C.FIRST:].astype(np.float64)) for r in runs}; print(set_, val, len(runs), "runs", len(sps), "splits", vs, flush=True); k = max(1, min(len(sps), procs // len(vs)))
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(job, [(v, set_, val, "m01", sps[j::k], f"{out}/{v}") for j in range(k) for v in vs]): print(x, flush=True)
        for x in pool.imap_unordered(C.combine, [(set_, val, s, ["m01"], f"{out}/{v}", Y) for v in vs for s in sps]): print("picked", *x, flush=True)
    print(f"ABLATE_DONE {set_} {time.time()-t:.0f}s")
