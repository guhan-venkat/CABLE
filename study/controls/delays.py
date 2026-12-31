"""T2: one delay at a time. The single linear model with its 40 components at one delay only, and heart rate at one delay only, against the fMRI before the 0.15 Hz filter.
    python delays.py SET OUT.json PROCS      SET C1a | C3     training people alone; penalty picked by leaving one training person out (../swap/swap.py linear)
Delay = from the middle of the 2 s EEG window (or the middle of the 0.8 s step of the heart-rate course) to the start of the volume; positive: the signal comes first. Volumes 12 to the end, r per scan and signal, mean of seven, scans in a person, people.
Also the sign: the correlation of heart rate itself with the global signal at every delay.
LESS=heart|body in the environment: these regressors of takeout.py are first taken out of the measured signals of every scan, and out of the predictions before scoring (added after the first two curves had been seen).
LESS=body+g7: the global signal of the same unfiltered fMRI at seven delays as well; with FINE=1 the finer regressors of Part V, and with OWN=DIR,DIR the predictions of its two models that see only the body. The file then also holds every signal by itself (eeg_signals: delays x people x 7).
MINVOL=n: scans with fewer than n scored volumes are left out of the fit and of the score."""
import os, sys; sys.path[:0] = [os.environ.get("MODEL", "/data/code/model30"), os.environ.get("SWAP", "/data/code/swap")]
from cablea import *
import swap
from heart_curves import rate
from scipy.stats import t as tdist
SIG = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]; LAGS = list(range(-13, 27)); LAM = [1., 10., 100., 1000., 10000.]
MINVOL = int(os.environ.get("MINVOL", "0"))                                                              # scans with fewer scored volumes take no part, neither in the fit nor in the score (as in takeout.py; the checkerboard scans of NATVIEW)
OWN = [{k[4:]: z[k] for f in sorted(Path(d).glob("*.npz")) for z in [np.load(f)] for k in z.files if k.startswith("ens|")} for d in os.environ.get("OWN", "").split(",") if d]
def columns(r, what):
    import takeout
    X = takeout.regressors(r)[what.replace("+g7", "")]
    if OWN: X = np.c_[tuple([X] + [np.asarray(P[r["run"]], float) for P in OWN])]                   # the predictions of the models that see only the body, each from weights of other people
    if not what.endswith("+g7"): return X
    y = np.asarray(r["Yraw"], np.float64)[:, 6]; N = len(y); return np.c_[X, np.stack([y[np.clip(np.arange(FIRST, N) + k, 0, N - 1)] for k in range(-3, 4)], 1)]
def job(a):
    set_, sp = a; runs = runs_of(set_, MEM["m01"]["fams"]); tr, te = splits_of(set_, runs, "to")[sp]; tr, te = ([i for i in q if len(runs[i]["Ynb"]) - FIRST >= MINVOL] for q in (tr, te)); use = sorted(set(tr) | set(te)); subs = [r["sub"] for r in runs]; VR = [vols(r) for r in runs]; F = {i: b9lib.featurize(runs[i], MEM["m01"]) for i in use}; n = {i: int(runs[i]["valid"].sum()) for i in tr}
    N = sum(n.values()); mu = sum(F[i][runs[i]["valid"]].sum(0) for i in tr) / N; C = np.zeros((len(mu),) * 2)
    for i in tr: x = F[i][runs[i]["valid"]]; C += x.T @ x
    C -= N * np.outer(mu, mu); lam, V = eigsh(C, k=CFG["K"], which="LA", v0=np.ones(len(mu)), tol=1e-7); o = np.argsort(-lam); lam, V = lam[o] / N, V[:, o]; Z = {i: np.clip(prior_z((F[i] - mu) @ V, lam), -3, 3) * np.sqrt(lam / lam[0]) for i in use}
    raw = lambda r: np.asarray(r["Yraw"], np.float64)[FIRST:]; Q = {}
    if os.environ.get("LESS"): import takeout; Q = {i: takeout.orth(columns(runs[i], os.environ["LESS"])) for i in use}
    less = lambda x, i: x - Q[i] @ (Q[i].T @ x) if i in Q else x; Y = [zs(less(raw(r), i)) if i in n or i in te else None for i, r in enumerate(runs)]; out = {}; HR = {i: rate(runs[i]) for i in use}
    for l in LAGS:
        X = {i: Z[i][np.clip(VR[i][1] - l, 0, len(Z[i]) - 1)] for i in use}; P, _ = swap.linear(X, Y, subs, tr, te, LAM, .3); d = (l - 1) * .8 + 1.; H = {}
        for i in use: v, _r = VR[i]; g, h = HR[i]; x = np.interp(v * runs[i]["tr"] - d, g, h); H[i] = ((x - x.mean()) / (h.std() + 1e-9))[:, None]
        B, _ = swap.linear(H, Y, subs, tr, te, LAM, .3)
        for i in te: out[runs[i]["run"], l] = (corr(less(P[i], i), Y[i]), corr(less(B[i], i), Y[i]), float(np.corrcoef(H[i][:, 0], Y[i][:, 6])[0, 1]))
    return out
if __name__ == "__main__":
    import multiprocessing as mp
    set_, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); runs = runs_of(set_, ["cf2"]); S = list(splits_of(set_, runs, "to")); sub = {r["run"]: r["sub"] for r in runs}; assert all(r.get("Yraw") is not None for r in runs); O = {}
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(job, [(set_, s) for s in S]): O.update(x)
    U = sorted({sub[n] for n, _ in O}); names = sorted({n for n, _ in O}); per = lambda c: np.array([[np.mean([np.mean(O[n, l][c]) for n in names if sub[n] == u]) for u in U] for l in LAGS]); E, H, G = per(0), per(1), per(2); d = [(l - 1) * .8 + 1. for l in LAGS]
    h = lambda v: tdist.ppf(.975, len(U) - 1) * v.std(1, ddof=1) / np.sqrt(len(U)); print(set_, len(U), "people"); [print(f"  {x:+6.1f} s   EEG {a.mean():.3f} (±{b:.3f})   heart rate {c.mean():.3f} (±{e:.3f})   correlation of heart rate with the global signal {g.mean():+.3f}") for x, a, b, c, e, g in zip(d, E, h(E), H, h(H), G)]
    json.dump(dict(set=set_, people=U, delay=d, eeg=E.round(5).tolist(), heart=H.round(5).tolist(), heart_with_global=G.round(5).tolist(), signals=SIG, eeg_signals=np.array([[np.mean([O[n, l][0] for n in names if sub[n] == u], 0) for u in U] for l in LAGS]).round(5).tolist()), open(out, "w")); print("DELAYS_DONE")
