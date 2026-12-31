"""python run_online.py held|ucl|nat [PROCS]: OUT/online_{set}.npz ({run}: bins x 4) and agreement with the saved beats"""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
import numpy as np, json, time; from pathlib import Path
import online as o, detect as d
O = Path("/data/out/heartcheck/refute")
def saved(b, n, dead=.2):
    rr = np.diff(b); ok = (rr > .4) & (rr < 1.8); T, rr = b[1:][ok] + dead, rr[ok]; x = np.full((n, 4), np.nan)
    for k in range(n):
        e = (k + 1) * .8; q = (T > e - 12) & (T <= e)
        if q.sum() >= 4: x[k] = 60 / rr[q][-4:].mean(), np.log(rr[q].std() + .005), 0, 0
    g = np.isfinite(x[:, 0]); return x[np.maximum.accumulate(np.where(g, np.arange(n), np.argmax(g)))]
def one(f):
    t = time.time(); z = np.load(f); e, sf, t0, b, end = z["e"].astype(float), float(z["sf"]), float(z["t0"]), z["beats"], float(z["end"]); n = int(end / .8) + 1; X = o.chains(e, sf, t0, n); x = o.two(X); s = saved(b, n); j = np.arange(30, n - 1)
    last = np.array([v[np.isfinite(v)][-1] if np.isfinite(v).any() else np.nan for v in X]); u = np.unique(np.round(X[np.isfinite(X)], 3)); fin = np.concatenate([X[k][np.isfinite(X[k]) & (X[k] > (k + 1) * .8 - 5.8) & (X[k] <= (k + 1) * .8 - 5)] for k in range(n)]); fin = np.sort(fin)      # beats as known 5 s later
    q = d.agree(b, fin, 26, end - 8); r = [float(np.corrcoef(x[j, c], s[j, c])[0, 1]) for c in (0, 1)]; ct = o.causal_test(e, sf, t0, n, n // 2) if hash(f.stem) % 6 == 0 or "sub" in f.stem else None
    return f.stem, x, dict(f1=q["f1"], off=q["off"], jitter=q.get("jitter"), r_rate=r[0], r_spread=r[1], mad=float(np.median(np.abs(x[j, 0] - s[j, 0]))), causal=ct, s=round(time.time() - t, 1))
if __name__ == "__main__":
    import multiprocessing as mp
    which, procs = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2; F = sorted((O / "ecg" / which).glob("*.npz"))
    if which == "nat": keep = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nat_runs.txt")).read().split()); F = [f for f in F if f.stem in keep]
    if len(sys.argv) > 3: F = F[:int(sys.argv[3])]
    S, Q, per = {}, {}, {}
    with mp.get_context("spawn").Pool(procs) as pool:
        for n, x, q in pool.imap(one, F): S[n] = x; Q[n] = q; per.setdefault(n.split("-scan")[0], []).append(q); print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in q.items()}, flush=True)
    np.savez(O / f"online_{which}.npz", **S); json.dump(Q, open(O / f"online_{which}.json", "w")); m = lambda k: np.array([np.mean([q[k] for q in v]) for v in per.values()])
    print("people", len(per), "| F1 median", round(float(np.median(m("f1"))), 4), "min", round(float(m("f1").min()), 3), "| r of the rate, median", round(float(np.median(m("r_rate"))), 3), "min", round(float(m("r_rate").min()), 3), "| r of the spread, median", round(float(np.median(m("r_spread"))), 3), "| causal test passed:", sum(bool(q["causal"] and q["causal"][0]) for q in Q.values()), "of", sum(q["causal"] is not None for q in Q.values())); print("ONLINE_DONE")
