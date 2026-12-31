"""Writes the weights file for gaps.py from the training code (../model/fill.py), offline version (EEG from 12 s after to 24 s before a volume), with the heart, unfiltered fMRI.
    python export_gaps.py SET SPLIT to|tv OUT.npz PICKED_DIR [members]"""
import os, sys
os.environ["OFFLINE"] = "1"; sys.path[:0] = [os.environ.get("MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../model"))]
from fill import *
import heart
SIGNALS = ["cuneus", "Heschl's gyrus", "middle frontal gyrus", "precuneus", "putamen", "thalamus", "global signal"]
def member(a):
    set_, sp, val, m, s = a; cfg = MEM[m]; runs = runs_of(set_, cfg["fams"]); tr, te = splits_of(set_, runs, val)[sp]; subs = [r["sub"] for r in runs]; F = {i: b9lib.featurize(runs[i], cfg) for i in tr}; N = sum(int(runs[i]["valid"].sum()) for i in tr); mu = sum(F[i][runs[i]["valid"]].sum(0) for i in tr) / N; D = len(mu); Cv = np.zeros((D, D))
    for i in tr: x = F[i][runs[i]["valid"]]; Cv += x.T @ x
    Cv -= N * np.outer(mu, mu); lam, V = eigsh(Cv, k=CFG["K"], which="LA", v0=np.ones(D), tol=1e-7); o = np.argsort(-lam); lam, V = lam[o] / N, V[:, o]; VR = {i: vols(runs[i]) for i in tr}
    l = np.arange(-15, CFG["L"] + 1); w, Q = np.linalg.eigh(np.exp(-.5 * ((l[:, None] - l[None]) * .8 / CFG["lagsd"]) ** 2)); k = w > w.max() * 1e-3; B = Q[:, k] * np.sqrt(w[k]); G = {}
    lag = lambda Z, row: np.einsum("nlk,lb->nbk", np.stack([np.where(((row - q >= 0) & (row - q < len(Z)))[:, None], Z[np.clip(row - q, 0, len(Z) - 1)], 0) for q in l], 1), B).reshape(len(row), -1); sc = lambda Z: np.clip((Z - Z.mean(0)) / (Z.std(0) + 1e-9), -3, 3)
    X = {i: np.c_[lag(sc((F[i] - mu) @ V) * np.sqrt(lam / lam[0]), VR[i][1]), np.sqrt(s["h"]) * lag(sc(heart.rows(runs[i])[:, [0, 1]]), VR[i][1])] for i in tr}; Y = {i: zs(runs[i]["Yraw"][FIRST:].astype(np.float64)) for i in tr}
    w, C, res = population(X, Y, subs, tr, s["lam"]); return {f"{m}.mu": mu, f"{m}.V": V, f"{m}.lam": lam, f"{m}.w": np.zeros((1, 30, 40, 7)), f"{m}.gap.w": w, f"{m}.gap.C": C, f"{m}.gap.noise": acov([res[i] for i in tr])[:, :NL], "gap.lags": B, "gap.h": np.array(s["h"]), "heart.var": np.ones(2), "alertness": np.array([0., 1.]), "people": np.array(len({subs[i] for i in tr})), "scans": np.array(len(tr))}
if __name__ == "__main__":
    import multiprocessing as mp
    set_, sp, val, out, picked = sys.argv[1:6]; ms = sys.argv[6].split(",") if len(sys.argv) > 6 else ["m01"]; s = json.loads(picked) if picked.startswith("{") else json.loads(str(np.load(Path(picked) / f"{sp}.npz")["picked"])); assert s["g"] == 0; print(s, flush=True); D = {}
    with mp.get_context("spawn").Pool(int(os.environ.get("PROCS", "2")), maxtasksperchild=1) as pool:
        for d in pool.imap(member, [(set_, sp, val, m, s) for m in ms]): D |= d
    np.savez_compressed(out, **{k: v.astype(np.float32) if k.endswith((".V", ".w", ".mu", ".C")) else v for k, v in D.items()}, signals=np.array(SIGNALS)); print("wrote", out, round(os.path.getsize(out) / 1e6, 1), "MB;", int(D["people"]), "people")
