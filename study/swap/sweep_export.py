"""Inputs of sweep.py as plain arrays (PROTOCOL.md, Part O).
    python sweep_export.py maps SET OUT PROCS      SET nb_dev17 | C1a | C3: CABLE's first member for every split, the same numbers as in swap.py
    python sweep_export.py morlet SUB OUT          SUB nb | c3: Morlet energies (MORLET = folder of ../fair/simple.py cache)
    python sweep_export.py lodo RUN OUT SPLIT ...  whole data sets left out (RUN of ../lodo/lodo.py, its split names), the numbers of its design
OUT/{set}/{split}.npz: x (rows x 800, float16; centred on the training rows and divided by one number for all inputs, as swap.py gives them to its network), y (rows x 7), names, start (first row of every
scan, and the number of rows), role (0 trains, 1 stops, 2 is tested), sub.  OUT/morlet/{sub}.npz: one array per scan, volumes 12 to the end x 1,040."""
import json, os, sys; from pathlib import Path
import numpy as np
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model14"), os.environ.get("LODO", "/data/code/lodo"), str(Path(__file__).resolve().parent)]
def save(p, X, Y, names, subs, tr, va, te):
    A = np.concatenate([X[i] for i in tr]); mu = A.mean(0); sd = np.sqrt(A.var(0).mean()) + 1e-12; del A; use = tr + va + te; p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, x=np.concatenate([((X[i] - mu) / sd).astype(np.float16) for i in use]), y=np.concatenate([Y[i] for i in use]).astype(np.float32), names=[names[i] for i in use], sub=[subs[i] for i in use], role=np.r_[np.zeros(len(tr), int), np.ones(len(va), int), np.full(len(te), 2)], start=np.r_[0, np.cumsum([len(Y[i]) for i in use])]); os.replace(tmp, p)
def job(a):
    from cablea import MEM, runs_of, vols, zs, b9lib, alertness, lag_basis, splits_of, design
    set_, only, out = a; cfg = MEM["m01"]; runs = runs_of(set_, cfg["fams"]); names = [r["run"] for r in runs]; subs = [r["sub"] for r in runs]; VR = [vols(r) for r in runs]; Y = [zs(r["Ynb"][v].astype(float)) for r, (v, _) in zip(runs, VR)]
    F = [b9lib.featurize(r, cfg) for r in runs]; n = [int(r["valid"].sum()) for r in runs]; mm = [f[r["valid"]].sum(0) for f, r in zip(F, runs)]; A = [alertness(r) for r in runs]; Bl = lag_basis(); full, less = splits_of(set_, runs, "tv"), splits_of(set_, runs, "to")
    for sp in only:
        tr, te = less[sp]; va = [i for i in full[sp][0] if i not in tr]
        if set_ == "nb_dev17": P = sorted({subs[i] for i in tr}); k = [q for j, q in enumerate(P) if j % 4 == 0]; va = [i for i in tr if subs[i] in k]; tr = [i for i in tr if subs[i] not in k]      # as in swap.py: four of the other people stop the networks
        assert va and not ({subs[i] for i in va} | {subs[i] for i in te}) & {subs[i] for i in tr}, sp
        G, _ = design(F, runs, n, mm, A, VR, tr, te + va, Bl); save(Path(out) / set_ / f"{sp}.npz", G, Y, names, subs, tr, va, te)
    return only
if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "maps":
        import multiprocessing as mp; from cablea import runs_of, splits_of
        set_, out, procs = sys.argv[2], sys.argv[3], int(sys.argv[4]); runs = runs_of(set_, ["cf2"]); sps = list(splits_of(set_, runs, "to")); print(set_, len(runs), "runs", len(sps), "splits", flush=True); del runs
        with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
            for x in pool.imap_unordered(job, [(set_, sps[j::procs], out) for j in range(procs) if sps[j::procs]]): print(x, flush=True)
    elif kind == "morlet":
        from cablea import runs_of, vols
        sub, out = sys.argv[2], Path(sys.argv[3]); R = runs_of(dict(nb="C1a", c3="C3")[sub], ["cf2"]); (out / "morlet").mkdir(parents=True, exist_ok=True); MOR = Path(os.environ["MORLET"]) / sub
        np.savez(out / "morlet" / f"{sub}.npz", **{r["run"]: np.nan_to_num(np.load(MOR / f"{r['run']}.npz")["g"].astype(np.float64))[vols(r)[0]].astype(np.float32) for r in R}); print(sub, len(R), "runs")
    else:
        import lodo
        run, out, only = sys.argv[2], Path(sys.argv[3]), sys.argv[4:]; sets = os.environ.get("SETS", "nb+rest+dg+ucl+nat").split("+"); I = lodo.Inputs(run, "maps", sets); S = lodo.splits(I, "lodo")
        for sp in only: tr, va, te = S[sp]; G = I.design(tr, tr + va + te); save(out / "lodo" / f"{sp}.npz", G, {i: I.M[i]["Y"] for i in tr + va + te}, I.name, I.sub, tr, va, te); print(sp, len(tr), len(va), len(te), "runs", sum(len(I.M[i]["Y"]) for i in tr), "training rows", flush=True); del G
    print("EXPORT_DONE", kind, flush=True)
