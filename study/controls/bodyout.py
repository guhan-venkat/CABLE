"""Part AC: models trained on fMRI from which the signals of the body have been regressed out.
    python bodyout.py targets SET OUTDIR HEART_DIR ALL_DIR [NAMES]      residual targets of every scan (OUTDIR/{scan}.npz: Ynb = volumes x 7, Q = orthonormal regressors of volumes 12 to the end)
    python bodyout.py linear  SET TARGETS OUT PROCS                      the single linear model (m01, constant weights, penalty by leaving out training people)
    python bodyout.py cable   SET TARGETS OUT PROCS                      the twelve members with constant weights
    python bodyout.py morlet  SET TARGETS OUT PROCS                      linear model and one hidden layer on Morlet energies (cells of ../swap/swap.py)
    python bodyout.py score   SET TARGETS RESULT.json NAME=KIND:PATH ... r of measured and predicted signals after both lost Q, scan by scan
Regressors: the set `body` of takeout.py with FINE=1, that is every recorded signal of the body over its delays and the predictions of the two linear models that never see the EEG (HEART_DIR, ALL_DIR).
The residual of every signal gets the standard deviation the signal had before, so that the networks train on targets of the size their settings were chosen for."""
import os, sys, time; from pathlib import Path; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.environ.get("SWAP", "/data/code/swap"), os.environ.get("MODEL", "/data/code/model31")]
import json, numpy as np
import cablea as C
FIRST = C.FIRST; RUNS = C.runs_of; TGT = os.environ.get("BODYOUT", "")
def replaced(set_, fams):
    """runs of the set with the residual targets in place of the measured ones"""
    out = RUNS(set_, fams)
    for r in out: y = np.load(f"{TGT}/{r['run']}.npz")["Ynb"]; assert y.shape == r["Ynb"].shape, r["run"]; r["Ynb"], r["Yraw"] = y, None
    return out
if TGT: import swap; C.runs_of = swap.runs_of = replaced
if __name__ == "__main__":
    what, set_ = sys.argv[1:3]; t = time.time()
    if what == "targets":
        os.environ["FINE"] = "1"; import takeout as X; out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); runs = RUNS(set_, ["cf2"]); Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs}; M = [X.get("cable:" + d, Y) for d in sys.argv[4:6]]; left = []
        for r in runs:
            n = r["run"]; own = [np.asarray(next(p for (_, q), p in m.items() if q == n), float) for m in M]; Q = X.orth(np.c_[tuple([X.regressors(r)["body"]] + own)]); y = Y[n]; e = y - Q @ (Q.T @ y); left.append(e.var(0) / y.var(0)); e = e * y.std(0) / e.std(0)
            np.savez(out / f"{n}.npz", Ynb=np.r_[np.zeros((FIRST, 7)), e].astype(np.float32), Q=Q.astype(np.float32))
        print(set_, len(runs), "scans, regressors", Q.shape[1], "share of variance left by signal", np.round(np.mean(left, 0), 3).tolist())
    elif what == "score":
        import takeout as X; from scipy.stats import t as T; T_, res = Path(sys.argv[3]), sys.argv[4]; runs = RUNS(set_, ["cf2"]); Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs}; Q = {n: np.load(T_ / f"{n}.npz")["Q"].astype(float) for n in Y}; r = {}
        for a in sys.argv[5:]:
            m, kind = a.split("=", 1); P = X.get(kind, Y); per = {}
            for (s, n), p in P.items():
                p = np.asarray(p, float); p = p if len(p) == len(Y[n]) else p[-len(Y[n]):]; u, v = X.less(p - p.mean(0), Q[n]), X.less(Y[n] - Y[n].mean(0), Q[n]); per.setdefault(n.split("-scan")[0], {}).setdefault(n, []).append(float(np.mean((u * v).sum(0) / np.sqrt((u * u).sum(0) * (v * v).sum(0) + 1e-12))))
            r[m] = {u: round(float(np.mean([np.mean(x) for x in q.values()])), 6) for u, q in sorted(per.items())}; assert sum(len(q) for q in per.values()) == len(Y), (m, "scans", sum(len(q) for q in per.values()), len(Y)); print(set_, m, round(float(np.mean(list(r[m].values()))), 4), flush=True)
        json.dump(dict(set=set_, r=r), open(res, "w"), indent=0)
    else:
        import multiprocessing as mp; out, procs = sys.argv[4], int(sys.argv[5]); assert TGT == sys.argv[3], "BODYOUT must name the folder of the targets, so that the worker processes find it too"
        runs = replaced(set_, ["cf2"]); sps = list(C.splits_of(set_, runs, "to")); print(what, set_, len(runs), "runs", len(sps), "splits", flush=True)
        with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
            if what == "morlet":
                for x in pool.imap_unordered(swap.job, [(set_, "morlet", [s], ["morlet:est", "morlet:mlp"], out) for s in sps]): print(x, flush=True)
            else:
                ms = ["m01"] if what == "linear" else C.ALL; Y = {r["run"]: C.zs(r["Ynb"][FIRST:].astype(np.float64)) for r in runs}; k = 3 if what == "linear" else 1
                for x in pool.imap_unordered(C.member_job, [(set_, "to", m, sps[i::k], out) for i in range(k) for m in ms]): print(x, flush=True)
                for x in pool.imap_unordered(C.combine, [(set_, "to", s, ms, out, Y) for s in sps]): print("picked", *x, flush=True)
        print(f"BODYOUT_DONE {what} {set_} {time.time() - t:.0f}s")
