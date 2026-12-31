"""Development test of the new start: 17 development people, first member, one left out in turn.   python warmdev.py NAME n0 a b [a3] [b2]      (run from the folder of the model)
n0: rows of the training people's spatial shape in the reference; a: rows of their mean, b: rows of their variance in the running scaling; a3: rows of mean 0 for the component scores (default a)
The training people's averages are taken from the training people of each split. PROCS in the environment."""
import json, os, sys, time; sys.path[:0] = [os.getcwd(), "/data/code/warm"]
import numpy as np, multiprocessing as mp
import cablea; from cablea import *; import warm
name = sys.argv[1]; n0, a, b = [float(x) for x in sys.argv[2:5]]; a3 = float(sys.argv[5]) if len(sys.argv) > 5 else a; b2 = float(sys.argv[6]) if len(sys.argv) > 6 else b; SET = os.environ.get("SET", "nb_dev17"); COV = Path(os.environ.get("COV", "/dev/shm/cov_nb")); LAM = (1e3, 3e3, 1e4, 3e4); PROCS = int(os.environ.get("PROCS", "17"))
runs = runs_of(SET, ["cf2"]); subs = [r["sub"] for r in runs]; VR = [vols(r) for r in runs]; Y = [zs(r["Ynb"][v].astype(np.float64)) for r, (v, _) in zip(runs, VR)]; Bl = lag_basis(); D = [COV / f"{r['run']}.npz" for r in runs]; SP = splits_of(SET, runs, "tv"); BW = np.sqrt(572 / 2457)
def cov(i): z = np.load(D[i]); return z["S"], z["K"]
OFF = os.environ.get("OFF")
def pz(R, lam):
    if OFF: return (R - R.mean(0)) / np.sqrt((CFG["n0"] * lam + len(R) * R.var(0)) / (CFG["n0"] + len(R)))
    n = np.arange(1, len(R) + 1)[:, None]; s1 = np.cumsum(R, 0); own = s1 / n; m = s1 / (a3 + n); v = np.maximum(np.cumsum(R ** 2, 0) / n - own ** 2, 0); s = np.sqrt((CFG["n0"] * lam + n * v) / (CFG["n0"] + n)); o = (R - m) / (s + 1e-9)
    if not a3: o[:2] = 0
    return o
cablea.prior_z = pz
XG = None
def shapes(i): return warm.shape(*cov(i))
def feat(i):
    """features with one shape for everybody (mean of all recordings): fast, for looking around only"""
    S, K = cov(i); own = None
    if OFF: own = (warm.full(np.nansum(S.astype(np.float64), 0)), warm.full(np.nansum(K.astype(np.float64), 0)), int(np.isfinite(S[:, 0, 0]).sum())); A_, T_ = warm.aligned(S, K, None, 0, step=10 ** 9, own=own)
    else: A_, T_ = warm.aligned(S, K, tuple(np.mean([s[j] for s in SH], 0) for j in (0, 1)), n0)
    x = np.c_[A_, T_].astype(np.float32); k = len(runs[i]["valid"]); return x[:k] if len(x) >= k else np.vstack([x, np.full((k - len(x), x.shape[1]), np.nan, np.float32)])
def one(sp):
    tr, te = SP[sp]; use = tr + te; t = time.time(); T = len; f = lambda x, r: x[:len(r["valid"])] if len(x) >= len(r["valid"]) else np.vstack([x, np.full((len(r["valid"]) - len(x), x.shape[1]), np.nan)])
    X = {}
    if XG is not None: X = {i: XG[i] for i in use}
    else:
        prior = tuple(np.mean([SH[i][j] for i in tr], 0) for j in (0, 1))
        for i in use: A_, T_ = warm.aligned(*cov(i), prior, n0); X[i] = f(np.c_[A_, T_], runs[i])
    if a or b or b2:
        m0 = np.mean([X[i][runs[i]["valid"]].mean(0) for i in tr], 0); v0 = np.mean([X[i][runs[i]["valid"]].var(0) for i in tr], 0); v1 = np.mean([lfilter(*warm.HP, warm.running(warm.fill(X[i], runs[i]["valid"], m0), m0, v0, a, b), axis=0).var(0) for i in tr], 0); stat = (m0, v0, v1)
    else: stat = None
    F = [None] * len(runs)
    for i in use:
        if OFF:
            from scipy.signal import filtfilt
            v = runs[i]["valid"]; x = X[i].astype(float); x = warm.fill(x, v, x[v].mean(0)); x = (x - x[v].mean(0)) / x[v].std(0); x = filtfilt(*warm.HP, x, axis=0) if OFF == "2" else x; Z = (x - x.mean(0)) / x.std(0)
        else: Z = warm.scaled(X[i], runs[i]["valid"], stat, a, b, b2)
        Z[:, 572:] *= BW; F[i] = Z
    n = [int(r["valid"].sum()) for r in runs]; mm = [None if x is None else x[r["valid"]].sum(0) for x, r in zip(F, runs)]; AL = [alertness(r) for r in runs]; G, _ = design(F, runs, n, mm, AL, VR, tr, te, Bl); Xc = {i: G[i] - G[i].mean(0) for i in tr}; pers = sorted({subs[i] for i in tr}); W = {}
    for q in pers:
        ii = [i for i in tr if subs[i] == q]; Xp = np.concatenate([Xc[i] for i in ii]); Yp = np.concatenate([Y[i] for i in ii])
        if len(Xp) <= Xp.shape[1]: e, U = eigh(Xp @ Xp.T, check_finite=False); e = np.maximum(e, 0); W[q] = (e, U.T @ Xp, U.T @ Yp)
        else: e, U = eigh(Xp.T @ Xp, check_finite=False); e = np.maximum(e, 1e-9); s = np.sqrt(e); W[q] = (e, s[:, None] * U.T, (U.T @ (Xp.T @ Yp)) / s[:, None])
    P, inner = {}, []
    for lam in LAM:
        Nq, bq = {}, {}
        for q in pers: e, M, Uy = W[q]; d = 1 / (CFG["rho"] * e + lam); Nq[q] = M * np.sqrt(d)[:, None]; bq[q] = M.T @ (d[:, None] * Uy)
        At = sum(x.T @ x for x in Nq.values()); bt = sum(bq.values()); J = np.arange(len(At))
        def solve(S, v): S = S.copy(); S[J, J] += 1; return cho_solve(cho_factor(S, lower=True, overwrite_a=True, check_finite=False), v, check_finite=False)
        w = solve(At, bt); P[lam] = {runs[i]["run"]: (G[i] @ w).astype(np.float32) for i in te}; sc = []
        for q in pers: w = solve(At - Nq[q].T @ Nq[q], bt - bq[q]); sc.append(np.mean([corr(G[i] @ w, Y[i]).mean() for i in tr if subs[i] == q]))
        inner.append(np.mean(sc))
    best = LAM[int(np.argmax(inner))]; return sp, best, P[best], time.time() - t
if __name__ == "__main__":
    t0 = time.time(); ctx = mp.get_context("fork")
    with ctx.Pool(PROCS) as p: SH = p.map(shapes, range(len(runs)))
    if os.environ.get("GLOBAL") or not n0 or OFF:
        with ctx.Pool(PROCS) as p: XG = p.map(feat, range(len(runs)), chunksize=1)
    with ctx.Pool(PROCS) as p: R = p.map(one, list(SP), chunksize=1)
    P = {n: v for r in R for n, v in r[2].items()}; O = Path(os.environ.get("OUTDIR", "/data/out/warm/dev")); O.mkdir(parents=True, exist_ok=True); np.savez(O / f"{name}.npz", **P)
    U = sorted(set(subs)); W = [(0, 1.5), (1.5, 3), (3, 5), (5, 10), (10, 25)]; tot = np.array([np.mean([corr(P[r["run"]], Y[i]).mean() for i, r in enumerate(runs) if r["sub"] == u]) for u in U]); q = {w: {} for w in W}
    for i, r in enumerate(runs):
        c = (zs(P[r["run"]].astype(float)) * Y[i]).mean(1); m = (np.arange(len(c)) + 12) * r["tr"] / 60
        for lo, hi in W:
            s = (m >= lo) & (m < hi)
            if s.sum() > 10: q[lo, hi].setdefault(r["sub"], []).append(c[s].mean())
    print(f"{name:24s} n0 {n0:.0f} a {a:.0f} b {b:.0f} a3 {a3:.0f} b2 {b2:.0f} | r {tot.mean():.4f} | by minute " + " ".join(f"{lo}-{hi} {np.mean([np.mean(v) for v in q[lo, hi].values()]):.3f}" for lo, hi in W if q[lo, hi]) + f" | lam {sorted({r[1] for r in R})} | {time.time() - t0:.0f} s", flush=True); (O / f"{name}.json").write_text(json.dumps(dict(n0=n0, a=a, b=b, a3=a3, b2=b2, people=U, r=tot.tolist())))
