"""A causal sleepiness readout learned from hand-scored stages (ds003768 rest and sleep runs), compared with the plain alpha/theta index.
EEG and stage labels only; no fMRI is read.   python stager.py THREADS"""
import sys, re, glob, json, warnings; warnings.filterwarnings("ignore")
import numpy as np
from pathlib import Path
from scipy.signal import lfilter
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
POST = [6,7,8,9,14,15,19,20,21]; REG = [[0,1,2,3,10,11,16,17],[4,5,18],[12,13,22,23,24,25],[6,7,14,15,19],[8,9,20,21]]
def hold(x): x = x.astype(np.float64); ok = np.isfinite(x).all(1); i = np.maximum.accumulate(np.where(ok, np.arange(len(x)), 0)); x = x[i]; x[:np.argmax(ok)] = x[np.argmax(ok)]; return x.reshape(len(x), 26, 22)
def cm(d, tau): a = np.exp(-.8 / tau); n = np.ones(len(d)); return lfilter([1 - a], [1, -a], d, axis=0) / (lfilter([1 - a], [1, -a], n)[:, None] if d.ndim > 1 else lfilter([1 - a], [1, -a], n))
def index(P): return P[:, POST, 4:6].mean((1, 2)) - P[:, POST, 1:3].mean((1, 2))
BANDS = [(0,1),(1,3),(3,4),(4,6),(6,7),(7,10),(10,14),(14,22)]      # 1-3, 3-7, 7-9, 9-13, 13-15, 15-21, 21-29, 29-45 Hz
def feats(P):
    G = np.stack([P[:, r][:, :, a:b].mean((1, 2)) for r in REG for a, b in BANDS], 1); G = G - G.mean(1, keepdims=True); s, l = cm(G, 15.), cm(G, 60.); v = np.sqrt(np.maximum(cm(G ** 2, 30.) - cm(G, 30.) ** 2, 0)); return np.concatenate([s, l, v], 1)
lab = {}
for p in glob.glob("/data/stages/*.tsv"):
    for x in open(p).read().splitlines()[1:]:
        a = re.fullmatch(r"(?:\d+\s+)?(task-\S+)\s+(\d+)\s+(.+?)\s*", x); lab[(Path(p).stem[:6] + "|" + a[1], int(a[2]))] = a[3]
rows = []
for root, task, key in ((Path("/data/evidence/bridge009/ds003768/cache3"), "rest", "v26_cf2"), (Path("/data/sleep/spec"), "sleep", "cf2")):
    for p in sorted(root.glob("*.npz")):
        sub, run = re.match(r"(sub-\d+)-run(\d+)", p.stem).groups(); P = hold(np.load(p)[key]); F = feats(P); ix = cm(index(P), 15.)
        for k in range(int(len(P) * .8 // 30)):
            s = lab.get((f"{sub}|task-{task}_run-{run}", k * 30), ""); i = min(int((k + 1) * 30 / .8) - 1, len(P) - 1)
            if s in ("W", "1", "2", "3"): rows.append((sub, task, min("W123".index(s), 2), F[i], ix[i]))
sub = np.array([r[0] for r in rows]); task = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows]); X = np.array([r[3] for r in rows]); ix = np.array([r[4] for r in rows]); U = sorted(set(sub)); fold = np.array([U.index(u) % 11 for u in sub])
print(len(rows), "epochs", len(U), "people; rest", (task == "rest").sum(), "sleep", (task == "sleep").sum(), "| W/N1/N2+", np.bincount(y)); np.savez("/data/sleep/stage_rows.npz", sub=sub, task=task, y=y, X=X, ix=ix)
def report(nm, v):
    for t in ("rest", "sleep"):
        m = task == t; both = [u for u in U if min((y[m & (sub == u)] > 0).sum(), (y[m & (sub == u)] == 0).sum()) >= 5]; has = [u for u in U if (m & (sub == u)).sum() > 9]
        print(f"{nm:34s} {t:5s} AUC pooled {roc_auc_score(y[m] > 0, v[m]):.3f} inside person {np.mean([roc_auc_score(y[m & (sub == u)] > 0, v[m & (sub == u)]) for u in both]):.3f} | person mean vs share asleep rho {spearmanr([v[m & (sub == u)].mean() for u in has], [(y[m & (sub == u)] > 0).mean() for u in has])[0]:+.2f} | rho with stage {spearmanr(v[m], y[m])[0]:+.2f}", flush=True)
report("alpha/theta index (negative)", -ix)
def cv(fit):
    v = np.zeros(len(y))
    for f in range(11): tr = fold != f; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; m = fit((X[tr] - mu) / sd, y[tr]); v[~tr] = m((X[~tr] - mu) / sd)
    return v
for C in (1e-3, 1e-2): report(f"logistic, 40 features x 3, C {C}", cv(lambda A, b: LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A, b > 0).decision_function))
for a in (1e3, 1e4): report(f"ridge on stage 0/1/2, penalty {a:g}", cv(lambda A, b: Ridge(alpha=a).fit(A, b).predict))
report("boosted trees on stage 0/1/2", cv(lambda A, b: HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=15, l2_regularization=10).fit(A, b).predict))
