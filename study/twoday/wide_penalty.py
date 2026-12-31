"""Exploratory, after the result: was the population model held back by the lowest penalty of the grid (1,000)?   python wide_penalty.py OUT PROCS
The same population model without the alertness term, penalties 100, 300 and 1,000, all twelve members, same folds. Prints the score on the training people (what the model picks by) and on the test people."""
import json, sys, time
from pathlib import Path
import nat_model as M, cablea, numpy as np
from cablea import zs, FIRST, corr
import runs as N
LAM = (100., 300., 1000.)
def member(a): M.patch(); cablea.GRID[:] = [dict(g=0., lam=l) for l in LAM]; return cablea.member_job(a)
def merge(a): M.patch(); cablea.GRID[:] = [dict(g=0., lam=l) for l in LAM]; return cablea.combine(a)
if __name__ == "__main__":
    import multiprocessing as mp
    out, procs = sys.argv[1], int(sys.argv[2]); M.patch(); R = M.nat_runs("natview", ["cf2"]); sps = list(M.nat_splits("", R, "tv")); Y = {r["run"]: zs(r["Ynb"][FIRST:].astype(np.float64)) for r in R}; U = M.used(); del R; t = time.time()
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(member, [("natview", "tv", m, None, out) for m in cablea.ALL]): print(x, round(time.time() - t), flush=True)
        for x in pool.imap_unordered(merge, [("natview", "tv", s, cablea.ALL, out, Y) for s in sps]): print("picked", *x[:2], flush=True)
    inner = np.array([np.load(Path(out) / f"{s}.npz")["inner"] for s in sps]); res = dict(penalties=LAM, training_people=np.round(inner, 4).tolist())
    for day in (1, 0):
        P = {}
        for s in sps:
            Z = [np.load(Path(out) / "parts" / f"{s}__{m}.npz") for m in cablea.ALL]
            for n in U["runs"]:
                q = N.person(n)
                if f"te|0|{n}" in Z[0].files and q in U["days"] and N.session(n) == U["days"][q][day]: P.setdefault(q, []).append([corr(np.mean([z[f"te|{j}|{n}"] for z in Z], 0), Y[n]).mean() for j in range(len(LAM))])
        res[f"test people, day {day + 1}"] = np.round(np.mean([np.mean(v, 0) for v in P.values()], 0), 4).tolist()
    print(json.dumps(res)); json.dump(res, open(Path(out) / "wide_penalty.json", "w"), indent=1)
