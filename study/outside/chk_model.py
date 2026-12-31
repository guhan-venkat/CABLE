"""Third addendum: the same model trained ONLY on the other people's checkerboard runs, all recorded during fMRI.   python chk_model.py fit|smooth OUT PROCS
Everything else as in out_model.py (same people left out, same members, same grid, same recordings to predict)."""
import sys, time
import out_model as M
_all = M.train_runs
def train_runs(arm): return [r for r in _all("all") if r["run"].endswith("-checker")] if arm == "chk" else _all(arm)
M.train_runs = train_runs
if __name__ == "__main__":
    import multiprocessing as mp
    M.patch(); what, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); arm, t = "chk", time.time(); R = M.runs_of(arm, []); sps = list(M.splits_of(arm, R, "tv")); Y = {r["run"]: M.zs(r["Ynb"][M.FIRST:].astype(float)) for r in R if r["train"]}; assert len(Y) == 36; print(what, "training runs", len(Y), "volumes", sum(len(y) for y in Y.values()), flush=True); del R
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        if what == "fit":
            for x in pool.imap_unordered(M.member, [(arm, "tv", m, None, out) for m in M.ALL]): print(x, round(time.time() - t), flush=True)
            for x in pool.imap_unordered(M.merge, [(arm, "tv", s, M.ALL, out, Y) for s in sps]): print("picked", *x[:3], flush=True)
        else:
            for x in pool.imap_unordered(M.smooth, [(arm, s, out, M.ALL) for s in sps]): print(x, round(time.time() - t), flush=True)
    print("DONE", what, arm, round(time.time() - t), "s", flush=True)
