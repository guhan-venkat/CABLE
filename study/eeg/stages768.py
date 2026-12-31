"""How well does the cleaned EEG tell the sleep stage?  The stages of ds003768 were scored by hand, every 30 s, by the authors of the dataset from their own cleaning of the EEG. EEG only, no fMRI is read.
It is a check of the cleaning on real recordings, made after all choices were fixed. Nothing was chosen with it.

  python stages768.py epochs OUT.npz PROCS FILE.npz...      log power of every 30 s epoch: median over its fifteen 2 s windows, 6 bands x 30 channels
  python stages768.py check  DIR STAGEDIR                    DIR holds old_rest.npz, old_sleep.npz, new_rest.npz, new_sleep.npz from the first command; STAGEDIR the files sub-XX-sleep-stage.tsv (ds003768, sourcedata)
 inside a run   one band, one region, runs with at least 4 epochs of both stages: area under the curve, mean over the runs of a person, then over people. Theta and delta should rise from wake to sleep, alpha should fall.
 other people   linear discriminant with shrinkage on log power, trained on other people (11 folds), tested on people it has never seen: Cohen's kappa for wake, N1, N2"""
import sys, os, re, glob
import numpy as np
from multiprocessing import Pool
from scipy.signal import butter, sosfiltfilt
BANDS = ((1, 4), (4, 8), (8, 12), (12, 16), (16, 30), (31, 45)); T = ("rest", "sleep")
def one(f):
    x = np.nan_to_num(np.load(f)["eeg"].astype(float) * 1e6); n = x.shape[1] // 7500; v = [sosfiltfilt(butter(4, b, "band", fs=250, output="sos"), x, axis=-1)[:, :n * 7500].reshape(30, n, 15, 500) for b in BANDS]
    return np.stack([np.median(np.log((q ** 2).mean(3) + 1e-6), 2) for q in v]).transpose(2, 0, 1).astype(np.float32)          # epochs x bands x channels
def labels(d):
    o = {}
    for p in glob.glob(d + "/*sleep-stage.tsv"):
        for l in open(p).read().splitlines()[1:]:
            a = re.fullmatch(r"(?:\d+\s+)?task-(\w+)_run-(\d+)\s+(\d+)\s+(.+?)\s*", l)
            if a: o[f"{a[1]}|{os.path.basename(p)[:6]}_run-{int(a[2])}", int(a[3]) // 30] = a[4]
    return o
def check(d, stages):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA; from sklearn.metrics import cohen_kappa_score as kappa, roc_auc_score as auc; from scipy.stats import wilcoxon; from clean768 import SCALP
    lab = labels(stages); Q = {v: {(f"{t}|{r}", int(k)): x for t in T for z in [np.load(f"{d}/{v}_{t}.npz")] for r, k, x in zip(z["run"], z["k"], z["x"])} for v in ("old", "new")}; K = sorted(k for k in Q["new"] if k in Q["old"] and lab.get(k) in ("W", "1", "2"))
    Y = np.array([lab[k] for k in K]); R = np.array([k[0] for k in K]); P = np.array([r.split("|")[1][:6] for r in R]); U = np.array(sorted(set(P))); X = {v: np.array([Q[v][k] for k in K]) for v in Q}; print(len(Y), "epochs in both versions:", {s: int((Y == s).sum()) for s in ("W", "1", "2")}, "|", len(set(R)), "runs,", len(U), "people")
    ch = lambda *c: [SCALP.index(q) for q in c]; m = lambda x, b, c=range(30): np.median(x[:, b][:, list(c)], 1); back, front, mid = ch("O1", "O2", "Oz"), ch("F3", "F4", "FC1", "FC2", "FC5", "FC6"), ch("C3", "C4", "CP1", "CP2", "CP5", "CP6")
    F = {"delta, frontal": lambda x: m(x, 0, front), "theta, all channels": lambda x: m(x, 1), "alpha, back of the head": lambda x: m(x, 2, back), "12-16 Hz, central": lambda x: m(x, 3, mid), "16-30 Hz, all channels": lambda x: m(x, 4), "31-45 Hz, all channels": lambda x: m(x, 5), "theta over alpha, back": lambda x: m(x, 1, back) - m(x, 2, back)}
    def inside(v, a, b):
        o = {}
        for r in sorted(set(R)):
            q = R == r; y = Y[q]
            if min((y == a).sum(), (y == b).sum()) >= 4: w = np.isin(y, (a, b)); o.setdefault(r.split("|")[1][:6], []).append(auc(y[w] == b, v[q][w]))
        return np.array([np.mean(o[p]) for p in sorted(o)])
    for a, b in (("W", "1"), ("W", "2"), ("1", "2")):
        print(f"stage {a} against {b}, inside a run: area under the curve (above .5: more power in the second)")
        for n, f in F.items(): x, y = inside(f(X["old"]), a, b), inside(f(X["new"]), a, b); print(f"   {n:24s} old {x.mean():.3f}  new {y.mean():.3f}  | {len(x)} people, higher in the new files in {int((y > x).sum())}, p {wilcoxon(x, y).pvalue:.2g}")
    fold = {p: k % 11 for k, p in enumerate(np.random.default_rng(0).permutation(U))}; g = np.array([fold[p] for p in P])
    def others(x):
        x = x.reshape(len(x), -1); h = np.empty(len(Y), Y.dtype)
        for k in range(11): t = g == k; h[t] = LDA(solver="lsqr", shrinkage="auto", priors=[1 / 3] * 3).fit(x[~t], Y[~t]).predict(x[t])
        return kappa(Y, h), np.array([kappa(Y[P == p], h[P == p]) for p in U])
    print("people never seen, stage from log power: Cohen's kappa")
    for n, b in (("all six bands", range(6)), ("delta", [0]), ("theta", [1]), ("alpha", [2])): (o, po), (w, pw) = (others(X[v][:, list(b)]) for v in ("old", "new")); q = (pw - po)[np.isfinite(pw - po)]; print(f"   {n:24s} old {o:.3f}  new {w:.3f}  | better in {int((q > 0).sum())} of {len(q)} people, p {wilcoxon(q).pvalue:.2g}")
if __name__ == "__main__":
    if sys.argv[1] == "epochs":
        F = sorted(sys.argv[4:])
        with Pool(int(sys.argv[3])) as p: E = p.map(one, F)
        np.savez_compressed(sys.argv[2], x=np.concatenate(E), run=np.concatenate([[os.path.basename(f)[:-4]] * len(e) for f, e in zip(F, E)]), k=np.concatenate([np.arange(len(e)) for e in E])); print(len(F), "files,", sum(map(len, E)), "epochs")
    if sys.argv[1] == "check": check(*sys.argv[2:4])
