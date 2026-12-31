"""H3: CABLE's inputs for ../fair/nets.py, one folder per left-out set. For every split of design lodo the 40 component scores of every run, components of the split's training people
exactly as in lodo.Inputs.design and before the running scaling, plus the targets of lodo.py.
    EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds python h3_export.py LODO_RUN OUT          (hub, one process)
Part L1: SETS=nb+rest+dg+ucl+nat+odd ONLY=odd writes the split that leaves out ds000116 (called c4 by nets.py), and OUT/h3_odd.json with its runs.
OUT/maps/{split}/m01/{set}/{scan}.npz   X (0.8 s rows x 40 scores), valid, tr (seconds per volume), k (40)          set: nb, c3 (= rest), dg, ucl, nat, the names nets.py uses
OUT/arr/{set}/{scan}.npz                sel (volumes 12 to the end), ev (unused with maps), y65 (volumes x 7, lodo.py's targets, zeros before volume 12), seven (0..6), row (lodo.py's row of every volume)
Checks, printed: rows of the volumes as nets.py computes them against lodo.py's; my scores through cablea.prior_z and cablea.lagged against lodo.Inputs.design; the scores are uncorrelated over
the training people with lodo's variances, so nets.py finds the same components again."""
import json, os, sys; from pathlib import Path
import numpy as np
sys.path[:0] = [os.environ.get("LODO", "/data/code/lodo"), os.environ.get("MODEL", "/data/code/model14"), os.environ.get("SWAP", "/data/code/swap")]
from cablea import source, TRS, prior_z, lagged
import lodo
from scipy.sparse.linalg import eigsh
HOME = dict(nb="nb", rest="c3", dg="dg", ucl="ucl", nat="nat", odd="c4"); SETS = os.environ.get("SETS", "nb+rest+dg+ucl+nat").split("+"); ONLY = os.environ.get("ONLY")

def components(I, tr):
    """the first lines of lodo.Inputs.design: mean, components and their variance from the valid rows of the training people"""
    N = 0; m = 0; C = 0
    for q in sorted({I.sub[i] for i in tr}): d, u = q.split(":"); z = np.load(I.p / d / f"{u}.mom.npz"); N += int(z["n"]); m = m + z["m"]; C = C + z["c"].astype(np.float64)
    mu = m / N; C -= N * np.outer(mu, mu); lam, V = eigsh(C, k=lodo.CFG["K"], which="LA", v0=np.ones(len(mu)), tol=1e-7); o = np.argsort(-lam); return mu, V[:, o], lam[o] / N

if __name__ == "__main__":
    run, out = sys.argv[1], Path(sys.argv[2]); I = lodo.Inputs(run, "maps", SETS); S = {k: v for k, v in lodo.splits(I, "lodo").items() if ONLY in (None, k)}; valid = {}
    if ONLY: (out / f"h3_{ONLY}.json").write_text(json.dumps({f"h3|{ONLY}": {k: [I.name[i] for i in v] for k, v in zip(("train", "val", "test"), S[ONLY])}}, indent=1))
    for d in SETS:
        for r in source(d, ["cf2"]): valid[f"{d}:{r['run']}"] = r["valid"]
    assert set(valid) == set(I.name), "runs of source() and of lodo.py differ"; bad = 0
    for i, n in enumerate(I.name):
        d, scan = n.split(":"); vol, row, Y = I.M[i]["vol"], I.M[i]["row"], I.M[i]["Y"]; nv = int(vol[-1]) + 1; assert np.array_equal(vol, np.arange(12, nv)) and len(Y) == len(vol), n
        r = np.round(np.arange(12, nv) * TRS[d] / .8 - .5).astype(int); bad += int((r != row).any()); assert row.max() < len(valid[n]) and np.isfinite(Y).all(), n
        y = np.zeros((nv, 7), np.float32); y[12:] = Y; p = out / "arr" / HOME[d] / f"{scan}.npz"; p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, sel=np.arange(12, nv), ev=np.zeros(nv - 12, int), y65=y, seven=np.arange(7), cols=np.arange(7), row=row)
    print("targets written for", len(I.name), "runs; rows different between nets.py and lodo.py in", bad, "runs", flush=True)
    for s, (tr, va, te) in S.items():
        mu, V, lam = components(I, tr); acc = 0; mean = 0; N = 0; keep = {}
        for i in tr + va + te:
            n = I.name[i]; d, scan = n.split(":"); f = np.load(I.p / I.set[i] / f"{I.runs[i][1]}.npy").astype(np.float64); Z = (f - mu) @ V; assert len(Z) == len(valid[n])
            p = out / "maps" / s / "m01" / HOME[d] / f"{scan}.npz"; p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, X=Z.astype(np.float32), valid=valid[n], tr=TRS[d], k=lodo.CFG["K"])
            if i in tr[:: max(1, len(tr) // 40)]: keep[i] = Z                                                              # some training runs kept for the design check
            if i in set(tr): v = Z[valid[n]]; acc = acc + v.T @ v; mean = mean + v.sum(0); N += len(v)
        c = acc / N - np.outer(mean / N, mean / N); off = np.abs(c - np.diag(np.diag(c))).max() / lam[-1]; vr = np.abs(np.diag(c) / lam - 1).max()
        pick = [te[0], te[len(te) // 2], va[0]] + list(keep)[:2]; G = I.design(tr, pick); err = 0
        for i in pick:
            X = np.load(out / "maps" / s / "m01" / HOME[I.set[i]] / f"{I.runs[i][1]}.npz")["X"].astype(np.float64); H = lagged(prior_z(X, lam), lam, I.M[i]["row"], I.Bl); err = max(err, float(np.abs(H - G[i]).max() / np.abs(G[i]).max()))
        print(f"{s}: {len(tr)} training runs, {len(va)} stopping, {len(te)} test; exported scores through CABLE's scaling and lags against lodo.py's design, largest relative difference {err:.1e} (runs {[I.name[i] for i in pick]}); "
              f"covariance of the scores over the training rows: largest off-diagonal {off:.1e} of the smallest variance, variances against lodo's {vr:.1e}", flush=True)
    print("EXPORT_DONE", flush=True)
