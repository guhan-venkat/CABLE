"""The project's own beat finder (clean768.beats1, ECG only), run again at the end of every 0.8 s bin on nothing but the last 60 s of ECG before that moment.
python cut.py held|ucl|nat PROCS -> OUT/cut_{set}.npz ({run}: bins x 4), same reading of the two numbers as heart.py"""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/data/code/heartlib", "/data/code2/jne/twoday/frozen"]
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
import numpy as np, json, time; from pathlib import Path
import online as o; from run_online import saved
O = Path("/data/out/heartcheck/refute")
def one(f):
    import clean768
    t = time.time(); z = np.load(f); e, sf, t0, b, end = z["e"].astype(float), float(z["sf"]), float(z["t0"]), z["beats"], float(z["end"]); n = int(end / .8) + 1; X = np.full((n, 24), np.nan); miss = 0
    for k in range(n):
        m = int((t0 + (k + 1) * .8) * sf); a = max(0, m - int(60 * sf)); x = e[a:min(m, len(e))]
        if len(x) < 5000: continue
        try: p = clean768.beats1(np.clip(x, *np.percentile(x, [.05, 99.95])), 0, len(x), 1., 30.)[0]
        except Exception: miss += 1; continue
        q = (np.asarray(p, float) + a)[-24:] / sf - t0; X[k, -len(q):] = q
    x = o.two(X); s = saved(b, n); j = np.arange(32, n - 1); return f.stem, x, dict(r_rate=float(np.corrcoef(x[j, 0], s[j, 0])[0, 1]), r_spread=float(np.corrcoef(x[j, 1], s[j, 1])[0, 1]), miss=miss, s=round(time.time() - t, 1))
if __name__ == "__main__":
    import multiprocessing as mp
    which, procs = sys.argv[1], int(sys.argv[2]); F = sorted((O / "ecg" / which).glob("*.npz"))
    if which == "nat": keep = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nat_runs.txt")).read().split()); F = [f for f in F if f.stem in keep]
    S, per = {}, {}
    with mp.get_context("spawn").Pool(procs) as pool:
        for n, x, q in pool.imap(one, F): S[n] = x; per.setdefault(n.split("-scan")[0], []).append(q); print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in q.items()}, flush=True)
    np.savez(O / f"cut_{which}.npz", **S); m = lambda k: np.array([np.mean([q[k] for q in v]) for v in per.values()]); print("people", len(per), "r of the rate, median", round(float(np.median(m("r_rate"))), 3), "min", round(float(m("r_rate").min()), 3), "| r of the spread, median", round(float(np.median(m("r_spread"))), 3), "min", round(float(m("r_spread").min()), 3)); print("CUT_DONE")
