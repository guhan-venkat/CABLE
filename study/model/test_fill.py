"""Checks of fill.py on real development data (one person, one member). python test_fill.py
1 krige equals the textbook conditional mean written out for one signal   2 hidden volumes cannot influence their own prediction   3 later EEG cannot influence earlier predictions of the population model
4 the test person's fMRI does not touch the population model"""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
import fill; from fill import *
rng = np.random.default_rng(0)
# 1
n, d = 60, 9; X = rng.normal(size=(n, d)); R = np.linalg.cholesky(np.eye(d) * .2); S = .8 * .9 ** np.arange(n)[None]; w = rng.normal(size=(d, 1)); y = rng.normal(size=(n, 1)); O, M = np.arange(0, 40), np.arange(40, n); U = X @ R
p = krige([(0, O, X[O] @ w, U[O], y[O])], (0, M, X[M] @ w, U[M]), S); K = X @ (np.eye(d) * .2) @ X.T + S[0][np.abs(np.arange(n)[:, None] - np.arange(n))] + FREE; q = X[M] @ w + K[np.ix_(M, O)] @ np.linalg.inv(K[np.ix_(O, O)]) @ (y[O] - X[O] @ w); print("1 largest difference from the textbook formula", float(np.abs(p - q).max()))
# 2-4: run the job twice, second time with changed data
base = fill.runs_of; out = Path("/data/out/fill/test"); import shutil; shutil.rmtree(out, ignore_errors=True)
fill.GAPS = [10]; fill.MINUTES = [5]; fill.SPARSE = [5]; pop = sys.argv[1] if len(sys.argv) > 1 else "/data/out/cablea/dev17c"
def go(tag, change=None):
    def rr(set_, fams):
        r = base(set_, fams)
        if change: change([q for q in r if q["sub"] == "sub05"], fams)
        return r
    fill.runs_of = rr; job(("nb_dev17", "tv", "m05", ["sub05"], pop, str(out / tag))); z = np.load(out / tag / "parts" / "sub05__m05.npz"); return {k: z[k] for k in z.files}
a = go("a"); n0 = [k.split("|")[4] for k in a if k.startswith("pop")][0]; N = len(a[f"pop|0|full|-|{n0}"]); blk = (np.arange(N) // 10) % 2
def hide(rs, fams):
    for r in rs: v = np.arange(FIRST, len(r["Yraw"])); r["Yraw"] = r["Yraw"].copy(); r["Yraw"][v[blk == 0]] = 1e3 * rng.normal(size=(int((blk == 0).sum()), r["Yraw"].shape[1])); f = filtfilt(*butter(5, .15 / (.5 / 2.1), "low"), r["Yraw"].astype(float), axis=0); f = f - f.mean(0); r["Ynb"] = f / np.quantile(np.abs(f), .95, axis=0)      # the scored target changes with them
b = go("b", hide)
z0 = lambda x: (x - x.mean(0)) / x.std(0)                                       # predictions are given in target units, whose scale (not their course) comes from the whole scan
for k in [k for k in a if k.startswith("gap|") and k.endswith(n0) and "cover" not in k]: print("2 hidden unfiltered volumes replaced by noise:", k, "change in the course of their prediction", float(np.abs(z0(a[k][blk == 0]) - z0(b[k][blk == 0])).max()), "| change in the other pass", float(np.abs(z0(a[k][blk == 1]) - z0(b[k][blk == 1])).max()))
def later(rs, fams):
    for r in rs:
        c = len(r["valid"]) // 2
        for f in list(fams) + ["abs"]: r[f] = r[f].copy(); r[f][c:] += rng.normal(size=r[f][c:].shape).astype(r[f].dtype) * 5
c = go("c", later); k = f"pop|0|full|-|{n0}"; df = np.abs(a[k] - c[k]).max(1); half = np.flatnonzero(df > 1e-5)[0]; print("3 EEG features of the second half changed: first volume whose prediction moves", int(half), "of", N, "| largest change before it", float(df[:half].max()))
def noy(rs, fams):
    for r in rs: r["Ynb"] = rng.normal(size=r["Ynb"].shape); r["Yraw"] = rng.normal(size=r["Yraw"].shape)
e = go("d", noy); print("4 test person's fMRI replaced by noise: change in the population prediction", float(np.abs(a[k] - e[k]).max()))
