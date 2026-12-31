"""After the lock, for the search for reasons only: the fitted main model as plain matrices, so that it can be applied to changed EEG features without a new fit.
    python export.py ARM FITDIR OUT PROCS        one file per member: for every fold mean, components, scale, weights for the 64 regions and the two global signals (setting picked by combine(); works for g = 0 only)
apply(model, fold, member, features) gives the prediction of one member. Checked against out_model.py: same predictions."""
import json, os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "3")
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import out_model as M, scoring as S
from scipy.sparse.linalg import eigsh
from cablea import MEM, ALL, CFG, vols, lag_basis, lagged, prior_z
import cablea
def job(a):
    arm, fit, out, m = a; p = Path(out) / f"{m}.npz"; t0 = time.time()
    if p.exists(): return m, 0
    M.patch(); cfg = MEM[m]; R = M.train_runs(arm); T = M.test_recs(); P = sorted({r["sub"] for r in R + T}); assert len(P) == 22; F = [M.featurize(r, cfg) for r in R]; Bl = lag_basis(); VR = [vols(r) for r in R]; Y = []
    for r, (v, _) in zip(R, VR): y, names = S.fmri(r["run"]); assert len(y) == len(v), r["run"]; Y.append(y)
    D0 = F[0].shape[1]; CC, SS, NN = {q: np.zeros((D0, D0)) for q in {r["sub"] for r in R}}, {q: np.zeros(D0) for q in {r["sub"] for r in R}}, {q: 0 for q in {r["sub"] for r in R}}
    for r, f in zip(R, F): x = f[r["valid"]]; CC[r["sub"]] += x.T @ x; SS[r["sub"]] += x.sum(0); NN[r["sub"]] += len(x)
    o = {}
    for k in range(M.NFOLD):
        pk = json.loads(str(np.load(Path(fit) / f"f{k}.npz")["picked"])); assert pk["g"] == 0; tr = [i for i, r in enumerate(R) if r["sub"] not in P[k::M.NFOLD]]; use = sorted({R[i]["sub"] for i in tr}); N = sum(NN[q] for q in use); mu = sum(SS[q] for q in use) / N
        lam_, V = eigsh(sum(CC[q] for q in use) - N * np.outer(mu, mu), k=CFG["K"], which="LA", v0=np.ones(D0), tol=1e-7); j = np.argsort(-lam_); lam_, V = lam_[j] / N, V[:, j]; At, bt = 0, 0
        for q in use:
            ii = [i for i in tr if R[i]["sub"] == q]; G = [lagged(prior_z((F[i] - mu) @ V, lam_), lam_, VR[i][1], Bl) for i in ii]; X = np.concatenate([g - g.mean(0) for g in G]); y = np.concatenate([Y[i] for i in ii]); XX = X.T @ X; c = cablea.cho_factor(CFG["rho"] * XX + pk["lam"] * np.eye(X.shape[1]), lower=True, check_finite=False); At = At + cablea.cho_solve(c, XX, check_finite=False); bt = bt + cablea.cho_solve(c, X.T @ y, check_finite=False)
        w = cablea.cho_solve(cablea.cho_factor(np.eye(len(At)) + (At + At.T) / 2, lower=True, check_finite=False), bt, check_finite=False); o.update({f"mu|{k}": mu.astype(np.float32), f"V|{k}": V.astype(np.float32), f"lam|{k}": lam_, f"w|{k}": w.astype(np.float32)})
    Path(out).mkdir(parents=True, exist_ok=True); t = p.with_suffix(".part.npz"); np.savez(t, **o, names=np.array(names)); os.replace(t, p); return m, round(time.time() - t0)
_B = None
def apply(E, k, r, x):
    """E: loaded file of one member; r: run dictionary (for the volumes); x: featurised recording"""
    global _B
    if _B is None: _B = lag_basis()
    lam_ = E[f"lam|{k}"]; return lagged(prior_z((x - E[f"mu|{k}"]) @ E[f"V|{k}"].astype(np.float64), lam_), lam_, vols(r)[1], _B) @ E[f"w|{k}"]
if __name__ == "__main__":
    import multiprocessing as mp
    arm, fit, out, procs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(job, [(arm, fit, out, m) for m in ALL]): print(x, flush=True)
    print("DONE export", flush=True)
