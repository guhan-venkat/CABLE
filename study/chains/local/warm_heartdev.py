"""Development of the heart's scaling at the start of a recording: heart alone, development people.   python heartdev.py SET PROCS OUT.json    (model folder; variants of heart.causal)"""
import json, os, sys; sys.path[:0] = [os.getcwd(), os.environ.get("SWAP", "/data/code/swap")]
from cablea import *
import heart, swap
from scipy.stats import t as tdist
person = lambda n: n.split('-')[0]; LAM = [1., 3., 10., 30., 100., 300., 1000., 3000.]; now = heart.causal
def parts(x, pop, n0=75):
    n = np.arange(1, len(x) + 1)[:, None]; m = np.cumsum(x, 0) / n; v = np.maximum(np.cumsum(x ** 2, 0) / n - m ** 2, 0); return n, m, np.sqrt((n0 * pop + n * v) / (n0 + n))
def fixed(x, pop, sd="pop", clip=3., first=0):
    """the scan's own first value (rows before `first`) as reference, for good; outliers are limited against the running mean"""
    n, m, s = parts(x, pop); w = np.clip(x, m - clip * s, m + clip * s); q = np.sqrt(pop) if sd == "pop" else s; return (w - x[:first + 1].mean(0)) / q
def slow(x, pop, tau):
    """reference = exponential mean of the past with time constant tau rows, starting from the first value"""
    a = np.exp(-1 / tau); m = np.empty_like(x); k = x[0].copy()
    for i in range(len(x)): k = a * k + (1 - a) * x[i]; m[i] = k
    _, mm, s = parts(x, pop); w = np.clip(x, mm - 3 * s, mm + 3 * s); return (w - m) / s
V = {"now": now, "fixed_popsd": lambda x, p: fixed(x, p), "fixed_ownsd": lambda x, p: fixed(x, p, "own"), "tau_60s": lambda x, p: slow(x, p, 75), "tau_150s": lambda x, p: slow(x, p, 188), "tau_300s": lambda x, p: slow(x, p, 375), "now_prior300": lambda x, p: now(x, p, 300)}
def job(a):
    set_, sp, cols = a; runs = runs_of(set_, ["cf2"]); subs = [r["sub"] for r in runs]; nm = [r["run"] for r in runs]; tr, te = splits_of(set_, runs, "tv")[sp]; use = sorted(set(tr) | set(te)); VR = [vols(r) for r in runs]; HR = {i: heart.rows(runs[i]) for i in use}; Y = [zs(r["Ynb"][FIRST:].astype(np.float64)) for r in runs]; out = {}
    for k, f in V.items():
        heart.causal = f; X = heart.maps(HR, use, tr, VR, cols=cols); P, info = swap.linear(X, Y, subs, tr, te, LAM, .3)
        for i in te: out[(k, nm[i])] = P[i].astype(np.float32)
    return out, {nm[i]: Y[i] for i in te}, {nm[i]: runs[i]["tr"] for i in te}
if __name__ == "__main__":
    import multiprocessing as mp
    set_, procs, res = sys.argv[1], int(sys.argv[2]), {}; sps = list(splits_of(set_, runs_of(set_, ["cf2"]), "tv")); P, Y, T = {}, {}, {}
    with mp.get_context("spawn").Pool(procs) as pool:
        for o, y, t in pool.imap_unordered(job, [(set_, s, (0, 1)) for s in sps]): P |= o; Y |= y; T |= t
    U = sorted({person(n) for n in Y}); W = [(0, 1.5), (1.5, 3), (3, 5), (5, 10), (10, 25)]
    def ppl(f): return np.array([np.nanmean([f(n) for n in Y if person(n) == u]) for u in U])
    ref = None
    for k in V:
        r = ppl(lambda n: corr(P[(k, n)].astype(float), Y[n]).mean()); g = ppl(lambda n: corr(P[(k, n)][:, 6:7].astype(float), Y[n][:, 6:7]).mean()); res[k] = r.tolist(); m = []
        for lo, hi in W:
            def one(n): t = (np.arange(len(Y[n])) + 12) * T[n] / 60; q = (t >= lo) & (t < hi); return (zs(P[(k, n)].astype(float)) * Y[n]).mean(1)[q].mean() if q.sum() > 8 else np.nan
            m.append(np.nanmean(ppl(one)))
        ref = r if ref is None else ref; d = r - ref; h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); print(f"{set_} {k:14s} r {r.mean():.4f} global {g.mean():.4f} | by minute", " ".join(f"{x:.3f}" for x in m), f"| minus now {d.mean():+.4f}±{h:.4f} {int((d > 0).sum())}/{len(d)}", flush=True)
    json.dump(res, open(sys.argv[3], "w")); print("HEARTDEV_DONE")
