"""Do the networks now get the very numbers of CABLE's linear model? cablea's own prior_z, lagged and lag basis against Data.prepare of nets.py --sizes cable, one split"""
import re, sys, numpy as np, torch
sys.path.insert(0, "/data/code/fairN"); from nets import *
src = open("/data/code/fairN/cablea.py").read(); CFG = dict(K=40, L=30, A=0, lagsd=1.5, n0=1000.)
i, j = src.index("def prior_z("), src.index("def design("); exec(src[i:j])
a = options(["--net", "siren", "--input", "m01", "--sizes", "cable"]); S = read_splits("/data/code/gpu/splits.json", "nb|loso_sub01"); sp = S["nb|loso_sub01"]; names = sorted({n for p in sp.values() for n in p})
D = Data("nb", names, a); D.prepare(sp); F_ = [f.cpu().numpy().astype(float) for f in D.F]; tr = [i for i, n in enumerate(names) if n in sp["train"]]
T = np.concatenate([F_[i][D.ok[i].cpu().numpy()] for i in tr]); mu = T.mean(0); w, V = np.linalg.eigh((T - mu).T @ (T - mu)); lam, V = w[::-1][:40] / len(T), V[:, ::-1][:, :40]; V = V * np.sign(V[np.abs(V).argmax(0), np.arange(40)])
rel = np.sqrt(lam / lam[0]); c = .2 / np.sqrt((rel ** 2).mean()); Bl = lag_basis(); worst = 0
for i in (0, 5, 20):
    row = D.row[i].cpu().numpy(); X = lagged(prior_z((F_[i] - mu) @ V, lam), lam, row, Bl)                                  # volumes x 800, as the linear model reads them
    M = D.M[torch.from_numpy(np.flatnonzero(D.scan == i)).cuda()].cpu().numpy()[:, :, 2:][:, :, ::-1] / c                       # volumes x 40 x 30 lags, youngest first
    Y = np.einsum("nkl,lb->nbk", M, Bl).reshape(len(row), -1); worst = max(worst, np.abs(X - Y).max()); print(names[i], X.shape, "largest number", round(np.abs(X).max(), 3), "largest difference", f"{np.abs(X - Y).max():.1e}")
print("constant", round(c, 4), "sizes 1 2 5 10 20 40", np.round(rel[[0, 1, 4, 9, 19, 39]], 3), "WORST", f"{worst:.1e}")
