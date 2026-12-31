"""What ../fair/nets.py makes of the exported scores, against a direct computation: its components (must be the exported ones, up to sign), running scaling, limit of 3, lags, rows of the volumes,
targets and the people it trains on.   python h3_check_nets.py ROOT          (GPU machine; ROOT/h3 and ROOT/splits)"""
import json, sys
import numpy as np, torch
import nets
R = sys.argv[1]; rng = np.random.default_rng(0)
for d in ("nb", "rest", "dg", "ucl", "nat"):
    a = nets.options(["--net", "siren", "--split", f"{R}/splits/h3_{d}.json", "--input", "m01", "--maps", f"{R}/h3/maps/{d}", "--arr", f"{R}/h3/arr"]); S = nets.read_splits(a.split); k, sp = next(iter(S.items()))
    D = nets.Data(k.split("|")[0], sorted({n for p in sp.values() for n in p}), a); D.prepare(sp); err = []; rows = 0; share = []
    tr = {D.names[i] for i in np.unique(D.scan[D.part["train"]])}; assert tr == set(sp["train"]) and not {n.split("-scan")[0] for n in tr} & {n.split("-scan")[0] for n in sp["val"] + sp["test"]}
    for i in rng.choice(len(D.names), 40, replace=False):
        n = D.names[i]; h, s = nets.home(n, "h3"); z = np.load(f"{R}/h3/maps/{d}/m01/{h}/{s}.npz"); t = np.load(f"{R}/h3/arr/{h}/{s}.npz"); X = z["X"].astype(np.float64); Z = np.zeros_like(X)
        for j in range(2, len(X)): Z[j] = (X[j] - X[:j + 1].mean(0)) / (X[:j + 1].std(0) + 1e-9)                                                        # mean and size of the scan's own past, row included; first two rows zero
        Z = np.clip(Z, -3, 3); w = np.flatnonzero(D.scan == i); row = t["row"]; rows += int((D.row[i].cpu().numpy() != row).any()); assert len(w) == len(row) and np.allclose(D.Y[w], t["y65"][12:])
        E = np.stack([np.where((row - l >= 0)[:, None], Z[np.maximum(row - l, 0)], 0) for l in range(30, 0, -1)], 2) * .2; M = D.M[torch.from_numpy(w).cuda()].cpu().numpy(); assert (M[:, :, :2] == 0).all() and M.shape[1:] == (40, 32)
        M = M[:, :, 2:]; sg = np.sign((M * E).sum((0, 2))); sg[sg == 0] = 1; err.append(np.abs(M * sg[:, None] - E).max()); share.append(float(np.min([np.corrcoef(M[:, c].ravel(), E[:, c].ravel())[0, 1] * sg[c] for c in range(40)])))
    j = json.load(open(a.split))[k]; print(f"{d}: 40 of {len(D.names)} scans; largest difference {max(err):.1e}, smallest r of a component {min(share):.6f}, scans with other rows {rows}; training windows {len(D.part['train'])} of {int(np.isin(D.scan, [D.names.index(n) for n in sp['train']]).sum())}, "
          f"people train/stop/test {[len({n.split('-scan')[0] for n in j[p]}) for p in ('train', 'val', 'test')]}", flush=True); del D; torch.cuda.empty_cache()
