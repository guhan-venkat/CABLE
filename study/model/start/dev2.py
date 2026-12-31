"""Development of the start of a recording, first member, no alertness, stored features.   python dev2.py CONFIGS.json PROCS      (run from the model folder; SET, OUTDIR in the environment)
CONFIGS: {name: {ref: pop|own, k: rows of the own start, a, b: rows for mean and variance (-1 = fixed for good), a3: rows for the mean of the component scores, hp: high-pass on, e, tau: weights that change with the time since the start}}
Everything a test person needs comes from the training people of the split and from the person's own past."""
import json, os, sys, time; sys.path[:0] = [os.getcwd()]
import numpy as np, multiprocessing as mp
import cablea, start; from cablea import *
from scipy.signal import lfilter, butter
SET = os.environ.get("SET", "nb_dev17"); FAMS = os.environ.get("FAMS", "fa_cf2,rc_cc7_2").split(","); LAM = (1e3, 3e3, 1e4, 3e4); INF = 1e9
runs = runs_of(SET, FAMS); subs = [r["sub"] for r in runs]; VR = [vols(r) for r in runs]; Y = [zs(r["Ynb"][v].astype(np.float64)) for r, (v, _) in zip(runs, VR)]; Bl = lag_basis(); SP = splits_of(SET, runs, "tv"); OK = [r["valid"] for r in runs]; TR = [r["tr"] for r in runs]
RAW, sizes = zip(*[start.raw(r, dict(fams=FAMS)) for r in runs]); sizes = sizes[0]; BW = np.concatenate([np.full(k, np.sqrt(sizes[0] / k)) for k in sizes]); AL = [alertness(r) for r in runs]; n_ = [int(v.sum()) for v in OK]
for r in runs: [r.pop(f) for f in FAMS if f in r]
def running(x, m0, v0, a, b):
    a = INF if a < 0 else a; b = INF if b < 0 else b; n = np.arange(1, len(x) + 1)[:, None]; s = np.cumsum(x, 0); own = s / n; v = np.maximum(np.cumsum(x ** 2, 0) / n - own ** 2, 0); o = (x - (a * m0 + s) / (a + n)) / (np.sqrt((b * v0 + n * v) / (b + n)) + 1e-9)
    if not b: o[:2] = 0
    return o
def one(job):
    c, sp = job; tr, te = SP[sp]; use = tr + te; a, b, a3 = c.get("a", 0), c.get("b", 0), c.get("a3", c.get("a", 0)); S = [RAW[i][OK[i]].astype(np.float64) for i in tr]; m0 = np.mean([s.mean(0) for s in S], 0); v0 = np.mean([s.var(0) for s in S], 0); del S
    def first(i): return m0 if c.get("ref", "pop") == "pop" else RAW[i][OK[i]][:c.get("k", 20)].astype(np.float64).mean(0)
    Z = {i: running(start.fill(RAW[i], OK[i], first(i) if (a or b) else 0.), first(i), v0, a, b) for i in use}
    if c.get("hp", 1): f_ = butter(c.get("ord", 2), c.get("fc", .002) * 1.6, btype="high"); Z = {i: lfilter(*f_, z, axis=0) for i, z in Z.items()}
    v1 = np.mean([Z[i].var(0) for i in tr], 0); F = [None] * len(runs)
    for i in use: F[i] = running(Z[i], 0., v1, a, b) * BW
    def pz(R, lam):
        n = np.arange(1, len(R) + 1)[:, None]; s1 = np.cumsum(R, 0); own = s1 / n; v = np.maximum(np.cumsum(R ** 2, 0) / n - own ** 2, 0); n0 = c.get("n0", CFG["n0"]); n0 = INF if n0 < 0 else n0; o = (R - s1 / ((INF if a3 < 0 else a3) + n)) / (np.sqrt((n0 * lam + n * v) / (n0 + n)) + 1e-9)
        if not a3: o[:2] = 0
        return o
    cablea.prior_z = pz if "clip" not in c else (lambda R, lam: pz(R, lam) * 3 / c["clip"]); mm = [None if x is None else x[OK[i]].sum(0) for i, x in enumerate(F)]; G, _ = design(F, runs, n_, mm, AL, VR, tr, te, Bl)
    if "clip" in c: G = {i: g * c["clip"] / 3 for i, g in G.items()}
    if c.get("e"): t = {i: np.exp(-VR[i][0] * TR[i] / 60 / c.get("tau", 3.))[:, None] for i in use}; G = {i: np.c_[G[i], np.sqrt(c["e"]) * t[i] * G[i]] for i in use}
    Xc = {i: G[i] - G[i].mean(0) for i in tr}; pers = sorted({subs[i] for i in tr}); W = {}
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
    b_ = int(np.argmax(inner)); return LAM[b_], P[LAM[b_]], inner[b_]
def report(name, P, extra=""):
    U = sorted(set(subs)); by = {u: [i for i in range(len(runs)) if subs[i] == u] for u in U}; L = max(len(y) for y in Y); E = [m for m in (3, 4, 6, 10) if m * 60 / 2.1 - 12 < L - 10] + [99]; W = [w for w in ((0, 1.5), (1.5, 3), (3, 5), (5, 10), (10, 25)) if w[0] * 60 / 2.1 < L]; g = lambda i, m: max(8, int(m * 60 / TR[i]) - 12); Q = [P[r["run"]].astype(float) for r in runs]
    R = np.array([[np.mean([corr(Q[i][:g(i, m)], Y[i][:g(i, m)]).mean() for i in by[u]]) for u in U] for m in E]); c = [(zs(q) * y).mean(1) for q, y in zip(Q, Y)]; t = [(np.arange(len(y)) + 12) * TR[i] / 60 for i, y in enumerate(Y)]
    m = [np.nanmean([np.nanmean([c[i][(t[i] >= lo) & (t[i] < hi)].mean() if ((t[i] >= lo) & (t[i] < hi)).sum() > 8 else np.nan for i in by[u]]) for u in U]) for lo, hi in W]
    print(f"{name:22s} whole {R[-1].mean():.4f} | first " + " ".join(f"{e}min {x:.3f}" for e, x in zip(E[:-1], R.mean(1))) + " | by minute " + " ".join(f"{x:.3f}" for x in m) + extra, flush=True); return R
if __name__ == "__main__":
    C = json.loads(Path(sys.argv[1]).read_text()); O = Path(os.environ.get("OUTDIR", f"/data/out/warm/dev2_{SET}")); O.mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(int(sys.argv[2]), maxtasksperchild=4) as p:
        for name, c in C.items():
            if (O / f"{name}.npz").exists(): z = np.load(O / f"{name}.npz"); report(name, {k: z[k] for k in z.files}); continue
            t0 = time.time(); R = p.map(one, [(c, sp) for sp in SP], chunksize=1); P = {n: v for r in R for n, v in r[1].items()}; np.savez(O / f"{name}.npz", **P); report(name, P, f" | inner {np.mean([r[2] for r in R]):.4f} lam {sorted({r[0] for r in R})} {time.time() - t0:.0f} s")
    print("DONE", flush=True)
