"""CABLE on the folds of BOLDFlow, with its two measures (Part W of PROTOCOL.md).
    TARGETS=65 FOLDS=NEW_FOLDS python connect5.py OUTDIR|none OUT.json [INNER_DIR]
T.Corr: r per region over time, mean over 64 regions, scans of a fold, folds. FC Corr: correlation of the 1,485 pairwise correlations of 55 cortical regions (its fixed list), predicted against measured scan (both measures after boldflow/metrics.py; MIT, notice in THIRD_PARTY.md). Volumes 13 on.
(a) template: mean Fisher-z connectivity of the training scans, no EEG   (b) prediction   (c) prediction plus covariance of the residuals of the training people (INNER_DIR: predictions of every training person by a model fitted without that person)   (d) both after the template has been regressed out"""
import json, os, sys; from pathlib import Path
import numpy as np; from scipy.stats import t as T
sys.path.insert(0, os.environ.get("MODEL", "/data/code/model31")); os.environ["TARGETS"] = "65"
from cablea import FOLDS, runs_of
OUT, DEST = sys.argv[1], sys.argv[2]; INNER = sys.argv[3] if len(sys.argv) > 3 else None
KEEP = np.setdiff1d(np.arange(64), (1, 8, 10, 14, 20, 21, 24, 46, 63)); U = np.triu_indices(55, 1)
z = lambda x: (x - x.mean(0)) / x.std(0); r = lambda a, b: float(np.corrcoef(a, b)[0, 1]); vec = lambda x: np.corrcoef(x[:, KEEP], rowvar=False)[U]
def left(a, t): X = np.c_[np.ones(len(t)), t]; return a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
runs = {q["run"]: q for q in runs_of("C1a", ["cf2"])}; Y = {n: np.asarray(q["Ynb"], float)[13:, :64] for n, q in runs.items()}; F = {n: vec(y) for n, y in Y.items()}
sp = json.loads((Path(FOLDS) / "confirm_splits.json").read_text())["C1a"]; R = {}
def put(m, k, n, v): R.setdefault(m, {}).setdefault(k, {})[n] = v
for s in sp:
    train = [n for n in runs if n not in s["test"] and n not in s["val"]]; assert not {n.split("-")[0] for n in train} & {n.split("-")[0] for n in s["test"]}
    tem = np.mean([np.arctanh(F[n]) for n in train], 0); tem_v = np.mean([np.arctanh(F[n]) for n in train + s["val"]], 0)
    for n in s["test"]: put("template", "fc", n, r(np.tanh(tem), F[n])); put("template with validation people", "fc", n, r(np.tanh(tem_v), F[n]))
    if OUT == "none": continue
    q = np.load(Path(OUT) / f"{s['name']}.npz"); A = None
    if INNER:
        E = []
        for f in sorted(Path(INNER).glob(f"{s['name']}_*.npz")):
            w = np.load(f)
            for k in w.files:
                if k.startswith("m01|"): n = k.split("|")[1]; assert n in train; p = np.asarray(w[k], float)[-len(Y[n]):, :64]; y = z(Y[n]); b = (z(p) * y).mean(0); e = y - z(p) * b; E.append((n, e.T @ e / len(e), b))      # b: r of the region, so that the prediction carries the share of variance it earned
        A = np.mean([e for _, e, _ in E], 0); B = np.mean([b for _, _, b in E], 0); assert len(E) == len(train), (len(E), len(train))
    for m, key in (("CABLE", "ens|"), ("first member", "m01|")):
        for n in s["test"]:
            p = np.asarray(q[key + n], float)[-len(Y[n]):, :64]; put(m, "t", n, float((z(p) * z(Y[n])).mean())); f = vec(p); put(m, "fc", n, r(f, F[n])); put(m, "fc beyond template", n, r(left(f, np.tanh(tem)), left(F[n], np.tanh(tem))))
            if A is not None: C = (z(p) * B).T @ (z(p) * B) / len(p) + A; d = np.sqrt(np.diag(C)); C = (C / d / d[:, None])[np.ix_(KEEP, KEEP)][U]; put(m + " with residual covariance", "fc", n, r(C, F[n])); put(m + " with residual covariance", "fc beyond template", n, r(left(C, np.tanh(tem)), left(F[n], np.tanh(tem))))
def ci(v): v = np.asarray(v); h = T.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return [float(v.mean()), float(v.mean() - h), float(v.mean() + h), len(v)]
res = {}
for m, D in R.items():
    for k, v in D.items():
        fold = [float(np.mean([v[n] for n in s["test"]])) for s in sp]; pe = {}; [pe.setdefault(n.split("-")[0], []).append(x) for n, x in v.items()]; res[f"{m}/{k}"] = dict(folds=fold, as_boldflow=float(np.mean(fold)), people=ci([np.mean(x) for _, x in sorted(pe.items())]), scans={n: round(x, 5) for n, x in v.items()}); print(f"{m:34s} {k:20s} mean of folds {np.mean(fold):.4f} (folds {np.round(fold, 3).tolist()}), people {res[f'{m}/{k}']['people'][0]:.4f} [{res[f'{m}/{k}']['people'][1]:.4f}, {res[f'{m}/{k}']['people'][2]:.4f}]")
six = [59, 44, 57, 53, 24, 46]
if OUT != "none":
    P = {k[4:]: np.asarray(v, float) for s in sp for k, v in np.load(Path(OUT) / f"{s['name']}.npz").items() if k.startswith("ens|")}; reg = {n: (z(P[n][-len(Y[n]):, :64]) * z(Y[n])).mean(0) for n in runs}; g = np.mean([np.mean([reg[n] for n in s["test"]], 0) for s in sp], 0); res["regions"] = g.round(4).tolist(); print("six regions (cuneus, Heschl, MFG anterior, precuneus anterior, putamen, thalamus):", g[six].round(3), "mean", round(float(g[six].mean()), 4))
json.dump(res, open(DEST, "w"))
