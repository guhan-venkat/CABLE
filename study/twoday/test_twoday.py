"""Checks of nat_model.py on a stand-in cache (features of resting runs, noise as fMRI).   python test_twoday.py CACHE_DIR WORKDIR MEMBER
1 which runs are known: only the other day (or the same day, or the other person), never the test run, never its film   2 the test run's own fMRI cannot change its prediction, the known fMRI does
3 the conditional mean equals the posterior mean of the weights written out   4 features kept in 32 bits give the same predictions as the original code"""
import json, os, sys, shutil
from pathlib import Path
c, work, m = sys.argv[1], Path(sys.argv[2]), sys.argv[3]; os.environ["NAT_CACHE_DIR"], os.environ["NAT_USED"], os.environ["NAT_FOLDS"] = c, c + "/used.json", "3"
import numpy as np, nat_model as M, runs as N, cablea, fill
names = M.used()["runs"]; bad = 0; seen = 0
for q in M.used()["days"]:
    for td in (0, 1):
        a, b = M.days(q)[1 - td], M.days(q)[td]
        for i, k in M.known_sets(q, td, names).items():
            assert N.person(i) == q and N.session(i) == b
            for arm, J in k.items():
                for j in J: seen += 1; bad += j == i or N.person(j) != q or N.session(j) != (b if arm == "same" else a) or (N.stim(i) != "rest" and (N.stim(i) == N.stim(j) or (arm != "daylen" and {N.stim(i), N.stim(j)} == {"dme", "dmh"}))) or (arm == "rest" and N.stim(j) != "rest")
print("1 known runs looked at", seen, "against a rule", bad)
shutil.rmtree(work, ignore_errors=True); base = M.nat_runs; q = sorted(M.used()["days"])[0]; one = ["nat0"]
M.patch(); cablea.GRID[:] = [dict(g=.15, lam=3e3)]; pop = work / "pop"
def popmodel(tag, feat): cablea.b9lib.featurize = feat; cablea.runs_of, cablea.splits_of = M.nat_runs, M.nat_splits; cablea.member_job(("natview", "tv", m, one, str(work / tag))); return np.load(work / tag / "parts" / f"nat0__{m}.npz")
z32, z64 = popmodel("pop", M.featurize32), popmodel("pop64", M._featurize); print("4 largest difference between 32-bit and 64-bit features, in units of the prediction's SD", max(float(np.abs(z32[k] - z64[k]).max() / z64[k].std()) for k in z64.files if k.startswith("te|")))
np.savez(work / "pop" / "nat0.npz", picked=json.dumps(cablea.GRID[0]))
def go(tag, change=None):
    def rr(s, f):
        R = base(s, f)
        for r in R:
            if change and change(r["run"]): r["Ynb"] = np.random.default_rng(5).normal(size=r["Ynb"].shape).cumsum(0)
        return R
    M.nat_runs = rr; cablea.runs_of = fill.runs_of = rr; M.cal((m, one, str(work / "pop"), str(work / tag))); M.nat_runs = base; z = np.load(work / tag / "parts" / f"nat0__{m}.npz"); return {k: z[k] for k in z.files}
a = go("a"); T = M.days(q); d2 = [n for n in names if N.person(n) == q and N.session(n) == T[1]]; d1 = [n for n in names if N.person(n) == q and N.session(n) == T[0]]; mx = lambda x, y, arm, L: max(float(np.abs(x[f"{arm}|{n}"] - y[f"{arm}|{n}"]).max()) for n in L if f"{arm}|{n}" in x) if any(f"{arm}|{n}" in x for n in L) else float("nan")
b = go("b", lambda n: n in d2); print("2 all fMRI of the test day replaced by noise: change of the predictions of that day", {arm: mx(a, b, arm, d2) for arm in ("pop", "day", "daylen", "sham", "own", "shift", "daym", "rest", "day5", "day10", "day20")}); t = d2[0]
e = go("e", lambda n: n == t); print("2 only the test run", t, "replaced: change in the arm that knows its day", mx(a, e, "same", [t]), "| in other runs of that day", round(mx(a, e, "same", [n for n in d2 if n != t]), 3)); f = go("f", lambda n: n in d1); print("2 the known day replaced: change", {arm: round(mx(a, f, arm, d2), 3) for arm in ("pop", "day", "own", "shift", "same", "sham")})
# 3 weights written out for one test run: w + S X' (X S X' + E)^-1 (y - X w), S = t2 (C + rho I)
cfg = M.MEM[m]; R = base("", cfg["fams"]); F = [M.featurize32(r, cfg) for r in R]; tr, te = M.nat_splits("", R, "")["nat0"]; n = [int(r["valid"].sum()) for r in R]; mm = [x[r["valid"]].sum(0) for x, r in zip(F, R)]; G, st = M.design(F, R, n, mm, [M.alertness(r) for r in R], [M.vols(r, 2.1) for r in R], tr, te, M.lag_basis()); g = .15
X = {i: np.c_[G[i], np.sqrt(g) * st[i] * G[i]] for i in tr + te}; Y = [M.zs(r["Ynb"][12:].astype(float)) for r in R]; w, C, res = fill.population(X, Y, [r["sub"] for r in R], tr, 3e3); Se = fill.acov([res[i] for i in tr]); Sg = 1e-3 * (C + .3 * np.eye(len(C))); ix = {r["run"]: i for i, r in enumerate(R)}
K = [ix[j] for j in M.known_sets(q, 1, names)[t]["day"]]; Xk = np.concatenate([X[j] for j in K]); from scipy.linalg import block_diag
s = 3; E = block_diag(*[Se[s][np.abs(np.arange(len(X[j]))[:, None] - np.arange(len(X[j])))] if len(X[j]) <= Se.shape[1] else fill.toep(Se[s], np.arange(len(X[j])), np.arange(len(X[j]))) for j in K]) + block_diag(*[np.full((len(X[j]),) * 2, fill.FREE) for j in K]); y = np.concatenate([(R[j]["Ynb"][12:, s].astype(float) - R[j]["Ynb"][12:, s].astype(float).mean()) / R[j]["Ynb"][12:, s].astype(float).std() for j in K])
th = w[:, s] + Sg @ Xk.T @ np.linalg.solve(Xk @ Sg @ Xk.T + E, y - Xk @ w[:, s]); p = X[ix[t]] @ th; print("3 largest difference from the weights written out", float(np.abs(p - a[f"day|{t}"][:, s]).max()), "SD of the prediction", round(float(p.std()), 4))
