"""The linear model of CABLE on other inputs (Part S: S1, S2, S5). Everything after the input is cablea.py as it is: running scaling, 40 components, smooth lags, own deviation of every training person, penalty picked inside
the training people; weights that do not move with alertness (g = 0).

    python arms.py SET OUTDIR PROCS ARMS [splits: all or a,b,c] [val: to|tv]
raw      average reference, log power and log covariance as they are; mean and SD of the training people; no high-pass: nothing is taken from the recording itself
level    the same, but level and spread of every feature come from the recording's own past, as in CABLE
popw     spectra and covariances whitened with one matrix per band from the training people, then as in `level`
own      CABLE: whitened with the average of the recording's own past, then as in `level` (the stored features)
fixed    whitened as in `own`; mean and SD of the training people, high-pass kept
rawhp    as `raw`, high-pass kept            popwfix  whitened as in `popw`; mean and SD of the training people, high-pass kept: a model that adapts to nothing in the new recording (Part V, V2)
selfw, othw, dayw   whitened with one matrix per band: the average over the recording itself, over the person's other recordings of the set (NATVIEW: same day), over the other day (WORK/cross/nat2/{person}/); then as in `level` (Part Z)
strw     as othw, but the matrices come from one other person, a training person of the split drawn at random, averaged over as many recordings as othw has (the control for how well a matrix is estimated)
othfix   as othw, and level and spread are the averages of those other recordings: nothing is taken from the recording that is predicted, high-pass kept
lab_w_l  features of the pretrained network (labram_feats.py), window w seconds, layer l, scaled as in `level`
mono, diff, loops   channels of the NeuroBOLT recordings that are not scalp EEG (eegs.py aux);  own16  CABLE's features on the 16 recordings that have loops
SET as in cablea.py. Writes OUTDIR/{arm}/{split}.npz in cablea.py's layout; read the key nostate|run."""
import os, sys, time; from pathlib import Path
os.environ["G0"] = "1"; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.environ.get("MODEL", "/data/code/model30")]
import numpy as np, cablea as C, start, eegs
C.CFG["K"] = int(os.environ.get("K", C.CFG["K"])); HP = start.HP; RUNS, SPLITS = C.runs_of, C.splits_of; OTHER = ("selfw", "othw", "dayw", "othfix", "strw"); FOLDWISE = ("popw", "popwfix", "strw"); RAWISH = ("raw", "rawhp", "level", "popw", "popwfix") + OTHER; M0V0 = []; LOOPS = lambda n: (z := np.load(eegs.WORK / f"aux/{n}.npz")) and "loops" in z.files
def key(r):
    """data set and file name of a run in eegs.py (RESTAS=nat: the NATVIEW runs, which are stored in the layout of ds003768)"""
    n = r["run"].split(":")[-1]; s = {"nb": "nb", "rest": os.environ.get("RESTAS", "rest"), "odd": "odd", "ucl": "ucl"}[r["set"]]; return s, f"sub-{n[3:5]}-run{int(n[-2:])}" if s == "ucl" else n
def load(set_, arm, tr=None):
    """all runs with the features of one arm; tr: training runs, for popw"""
    out = RUNS(set_, ["fa_cf2", "rc_cc7_2"] if arm in ("own", "fixed", "own16") else ["cf2"])
    if arm in ("loops", "own16"): out = [r for r in out if LOOPS(key(r)[1])]
    if arm in ("own", "fixed", "own16"): return out
    if arm in ("popw", "popwfix"):
        M = [np.load(eegs.WORK / "cross/{}/{}.npz".format(*key(out[i]))) for i in tr]; I = np.eye(26); f = lambda R: eegs.inv_half(R + 1e-3 * np.trace(R, axis1=1, axis2=2)[:, None, None] / 26 * I); W = (f(np.mean([z["ms"] for z in M], 0)), f(np.mean([z["mv"] for z in M], 0)))
    if arm in OTHER:                                                                  # one pair of matrix sets per recording
        files = [eegs.WORK / "cross/{}/{}.npz".format(*key(r)) for r in out]; who = [r["sub"] for r in out]; I = np.eye(26); fm = lambda R: eegs.inv_half(R + 1e-3 * np.trace(R, axis1=1, axis2=2)[:, None, None] / 26 * I)
        if arm == "strw": T = sorted({who[i] for i in tr}); g = np.random.default_rng(0); ring = [T[j] for j in g.permutation(len(T))]; PART = {a: b for a, b in zip(ring, ring[1:] + ring[:1])}; PART.update({p: T[g.integers(len(T))] for p in sorted(set(who) - set(T))})
        def src(i):
            if arm == "strw": return [files[j] for j in range(len(out)) if who[j] == PART[who[i]]][:max(1, who.count(who[i]) - 1)]
            day = sorted((eegs.WORK / "cross/nat2" / key(out[i])[1].split("-")[0].split("_")[-1]).glob("*.npz")) if arm == "dayw" else []; o = [files[j] for j in range(len(out)) if who[j] == who[i] and j != i]; return [files[i]] if arm == "selfw" else day or o or [files[i]]
        MS = {f: (lambda z: (z["ms"], z["mv"]))(np.load(f)) for f in {f for i in range(len(out)) for f in src(i)}}; W1 = [(fm(np.mean([MS[f][0] for f in src(i)], 0)), fm(np.mean([MS[f][1] for f in src(i)], 0))) for i in range(len(out))]; SRC = [src(i) for i in range(len(out))]; M0V0.clear()
    for ir, r in enumerate(out):
        s, n = key(r); keep = {k: r[k] for k in ("run", "sub", "valid", "Ynb", "Yraw", "abs", "tr", "set")}; k = len(r["valid"]); r.clear(); r.update(keep)
        if arm in RAWISH: z = np.load(eegs.WORK / f"cross/{s}/{n}.npz"); assert len(z["S"]) >= k, (n, len(z["S"]), k); w = W if arm in ("popw", "popwfix") else W1[ir] if arm in OTHER else (None, None); r["x1"], r["x2"] = eegs.logdiag(z["S"][:k], w[0]), eegs.logm(z["V"][:k], w[1]); q = np.isfinite(r["x1"]).all(1) & np.isfinite(r["x2"]).all(1); assert (q | ~r["valid"]).mean() > .99, n; r["valid"] = r["valid"] & q
        if arm == "othfix":                                                             # level and spread of the person's other recordings, whitened with the same matrices (every third row)
            a, b = [], []
            for f in SRC[ir]: z = np.load(f); o = np.flatnonzero(z["ok"])[::3]; x = np.concatenate([eegs.logdiag(z["S"][o], w[0]), eegs.logm(z["V"][o], w[1])], 1).astype(np.float64); a.append(np.nanmean(x, 0)); b.append(np.nanvar(x, 0))
            M0V0.append((np.mean(a, 0), np.mean(b, 0)))
        if arm in RAWISH: pass
        elif arm.startswith("lab_"): _, w, l = arm.split("_"); r["x1"] = np.load(eegs.WORK / f"labram/{s}/{n}__w{w}_l{l}.npy")[:k]; r["valid"] = r["valid"] & np.isfinite(r["x1"]).all(1)
        else: r["x1"] = np.load(eegs.WORK / f"aux/{n}.npz")[arm][:k]; r["valid"] = r["valid"] & np.isfinite(r["x1"]).all(1)
    return out
def folds(set_, runs, val, arm):
    if arm not in ("loops", "own16"): return SPLITS(set_, runs, val)
    s = [r["sub"] for r in runs]; return {f"loso_{u}": ([i for i, x in enumerate(s) if x != u], [i for i, x in enumerate(s) if x == u]) for u in sorted(set(s))}
def patch(arm, set_, val, split):
    C.runs_of = lambda s_, fams: load(s_, arm, SPLITS(s_, RUNS(s_, ["cf2"]), val)[split][0] if arm in FOLDWISE else None); C.splits_of = lambda s_, runs, v: folds(s_, runs, v, arm)
    C.MEM = {**C.MEM, "m01": dict(C.MEM["m01"], fams=["fa_cf2", "rc_cc7_2"] if arm in ("own", "fixed", "own16") else ["x1", "x2"] if arm in RAWISH else ["x1"])}
    C.START, C.CFG["n0"], start.HP = ([1e9, 1e9], 1e9, (np.array([1.]), np.array([1.])) if arm == "raw" else HP) if arm in ("raw", "fixed", "rawhp", "popwfix", "othfix") else (None, 1000., HP); start.scale = scale_other if arm == "othfix" else SCALE
def scale_other(R, sizes, ok, tr, use, a, b):
    """start.scale with a level and a spread of its own for every recording (M0V0) in place of the averages of the training people"""
    assert len(M0V0) == len(R); Z = {i: start.lfilter(*HP, (start.fill(R[i], ok[i], M0V0[i][0]) - M0V0[i][0]) / (np.sqrt(M0V0[i][1]) + 1e-9), axis=0) for i in use}; v1 = np.mean([Z[i].var(0) for i in tr], 0)
    w = np.concatenate([np.full(k, np.sqrt(sizes[0] / k)) for k in sizes]); return {i: (start.running(z, 0., v1, a, b) * w).astype(np.float32) for i, z in Z.items()}
SCALE = start.scale
def job(a): arm, set_, val, sps, out = a; patch(arm, set_, val, sps[0]); return (arm, sps) + C.member_job((set_, val, "m01", sps, f"{out}/{arm}"))
if __name__ == "__main__":
    import multiprocessing as mp
    set_, out, procs, arms = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(","); only = None if len(sys.argv) < 6 or sys.argv[5] == "all" else sys.argv[5].split(","); val = sys.argv[6] if len(sys.argv) > 6 else "to"; t = time.time(); J, S = [], {}; base = RUNS(set_, ["cf2"])
    for arm in arms:
        runs = [r for r in base if arm not in ("loops", "own16") or LOOPS(key(r)[1])]; S[arm] = [s for s in folds(set_, runs, val, arm) if not only or s in only]; k = len(S[arm]) if arm in FOLDWISE else max(1, min(len(S[arm]), int(os.environ.get("CHUNKS", "4")))); J += [(arm, set_, val, S[arm][i::k], out) for i in range(k)]
    Y = {r["run"]: C.zs(r["Ynb"][C.FIRST:].astype(np.float64)) for r in base}; print(set_, val, len(base), "runs", {a: len(s) for a, s in S.items()}, len(J), "jobs", flush=True)
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(job, J): print(x, flush=True)
        for x in pool.imap_unordered(C.combine, [(set_, val, s, ["m01"], f"{out}/{arm}", Y) for arm in arms for s in S[arm]]): print("picked", *x, flush=True)
    print(f"ARMS_DONE {set_} {time.time()-t:.0f}s")
