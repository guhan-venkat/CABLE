"""Writes the weights file for cable.py from the training code (../model/cablea.py).

    python export_weights.py SET SPLIT to|tv OUT.npz PICKED_DIR [HEART]        settings g and lambda (and h) as picked in PICKED_DIR/SPLIT.npz (output of cablea.py)

The weights are stored for every delay and component: the 20 smooth functions of the delay are multiplied out."""
import os, sys
sys.path[:0] = [os.environ.get("MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../model"))]
from cablea import *
SIGNALS = ["cuneus", "Heschl's gyrus", "middle frontal gyrus", "precuneus", "putamen", "thalamus", "global signal"]
def member(a):
    set_, sp, val, m, s = a; cfg = MEM[m]; runs = runs_of(set_, cfg["fams"]); tr, te = splits_of(set_, runs, val)[sp]; F = {i: b9lib.featurize(runs[i], cfg) for i in tr}; Bl = lag_basis(); subs = [r["sub"] for r in runs]
    N = sum(int(runs[i]["valid"].sum()) for i in tr); mu = sum(F[i][runs[i]["valid"]].sum(0) for i in tr) / N; D = len(mu); Cv = np.zeros((D, D))
    for i in tr: x = F[i][runs[i]["valid"]]; Cv += x.T @ x
    Cv -= N * np.outer(mu, mu); lam, V = eigsh(Cv, k=CFG["K"], which="LA", v0=np.ones(D), tol=1e-7); o = np.argsort(-lam); lam, V = lam[o] / N, V[:, o]; VR = {i: vols(runs[i]) for i in tr}
    A = {i: alertness(runs[i])[np.clip(VR[i][1] - 1, 0, None)] for i in tr}; aa = np.concatenate([A[i] for i in tr]); st = {i: np.clip((A[i] - aa.mean()) / aa.std(), -3, 3)[:, None] for i in tr}; g, h = s["g"], s.get("h", 0.); H = dict.fromkeys(tr); out = {}
    if h: import heart; HR = {i: heart.rows(runs[i]) for i in tr}; H = heart.maps(HR, tr, tr, VR); out["heart.var"] = np.mean([HR[i][:, [0, 1]].var(0) for i in tr], 0)
    X = {i: inputs(lagged(prior_z((F[i] - mu) @ V, lam), lam, VR[i][1], Bl), st[i], g, H[i], h) for i in tr}; X = {i: x - x.mean(0) for i, x in X.items()}; Y = {i: zs(runs[i]["Ynb"][VR[i][0]].astype(np.float64)) for i in tr}; n = next(iter(X.values())).shape[1]; At, bt = np.eye(n), 0.
    for q in sorted({subs[i] for i in tr}): Xp = np.concatenate([X[i] for i in tr if subs[i] == q]); Yp = np.concatenate([Y[i] for i in tr if subs[i] == q]); S = Xp.T @ Xp; f = cho_factor(s["lam"] * np.eye(n) + CFG["rho"] * S); At += cho_solve(f, S); bt = bt + cho_solve(f, Xp.T @ Yp)
    w = np.linalg.solve(At, bt); K, B = CFG["K"], Bl.shape[1]; wide = lambda v, k: np.einsum("lb,bks->lks", Bl, v.reshape(B, k, -1)); W = [wide(w[:K * B], K)] + ([np.sqrt(g) * wide(w[K * B:2 * K * B], K)] if g else [])
    if h: out[f"{m}.heart"] = np.sqrt(h) * wide(w[-2 * B:], 2)
    return {**out, f"{m}.mu": mu, f"{m}.V": V, f"{m}.lam": lam, f"{m}.w": np.stack(W), "alertness": np.array([aa.mean(), aa.std()]), "people": np.array(len({subs[i] for i in tr})), "scans": np.array(len(tr))}
if __name__ == "__main__":
    import multiprocessing as mp
    set_, sp, val, out, picked = sys.argv[1:6]; s = json.loads(str(np.load(Path(picked) / f"{sp}.npz")["picked"])); print(set_, sp, s, flush=True); D = {}
    with mp.get_context("spawn").Pool(int(os.environ.get("PROCS", "4")), maxtasksperchild=1) as pool:
        for d in pool.imap(member, [(set_, sp, val, m, s) for m in ALL]): D |= d
    np.savez_compressed(out, **{k: v.astype(np.float32) if k.endswith((".V", ".w", ".mu", ".heart")) else v for k, v in D.items()}, signals=np.array(SIGNALS)); print("wrote", out, round(os.path.getsize(out) / 1e6, 1), "MB,", int(D["people"]), "people")
