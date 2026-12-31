"""The registered CABLE (12 members, recipe unchanged) trained on ds003768 rest runs and applied to the held-out people's sleep runs.
python registered_sleep.py OUTDIR PROCS      saves predictions, prints no score"""
import sys; sys.path[:0] = ["/data/code/cable2", "/data/code/bridge009"]
from cablea import *
def job(a):
    m, out = a; cfg = MEM[m]; runs = runs_of("C3sleep", cfg["fams"]); F = {i: b9lib.featurize(r, cfg) for i, r in enumerate(runs)}; o = {}
    for r in runs: r["Y7"] = np.load(EV / f"ds003768/cache3/sub-{r['run'][3:5]}-run{int(r['run'][-2:])}.npz")["Y7"] if not r["run"].startswith("sleep_") else None
    for sp, (tr, te) in splits_of("C3sleep", runs, "tv").items():
        use = tr + te; rr = [runs[i] for i in use]; D, mn = b9lib.build_designs(rr, {k: F[i] for k, i in enumerate(use)}, list(range(len(tr))), cfg); W, _, _ = b9lib.ridge_nested(rr, D, "Y7", list(range(len(tr))), mn)
        for k in range(len(tr), len(use)): o[rr[k]["run"]] = zs((D[k] @ W)[vols(rr[k], 2.1)[1]]).astype(np.float32)
    Path(out).mkdir(parents=True, exist_ok=True); np.savez(Path(out) / f"{m}.npz", **o); return m
if __name__ == "__main__":
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(int(sys.argv[2]), maxtasksperchild=1) as pool:
        for m in pool.imap_unordered(job, [(m, sys.argv[1]) for m in ALL]): print(m, flush=True)
