"""Exploration on the 17 development people: at which frequencies does the EEG-fMRI relation change with alertness?   python flipspec.py [nb]
For every 2 Hz bin: coupling (3-8 s later, all channels) per person, then its rank correlation with the person's alertness; and the mean coupling of the least and most alert thirds."""
import sys; sys.path.insert(0, "/data/code/alert"); from coupling import *
import warnings; warnings.filterwarnings("ignore")
t = np.load("/data/bench/targets.npz"); rows = {}
def reg_of(x, row): z = rz(x); return np.mean([np.where(row - l >= 0, z[np.maximum(row - l, 0)], 0.) for l in LAGS], 0)
G = {"all": ALLC, "front": [0, 1, 2, 3, 10, 11, 16, 17], "back": POST, "vertex": [4, 5, 18]}
for p in sorted(glob.glob(str(EV / "feat2/*.npz"))):
    n = Path(p).stem; sub = n.split("-scan")[0]
    if sub in HELD: continue
    P = hold(np.load(p)["cf2"]); s = Scan(sub, n, np.load(p)["cf2"], t[f"Ynb|{n}"]); row = np.clip(np.round(s.vol * TR / BIN - .5).astype(int), 0, len(P) - 1)
    Pw = np.exp(P); f = np.arange(2, 45, 2).astype(float); fit = [0] + list(range(8, 22)); X = np.c_[np.ones(len(fit)), np.log(f[fit])]; M = P.mean(1)                       # line through 1-3 and 17-45 Hz of the channel-mean log spectrum
    ab = np.linalg.lstsq(X, M[:, fit].T, rcond=None)[0]; per = M - (ab[0][:, None] + ab[1][:, None] * np.log(f)[None]); d = dict(alert=s.alert.mean())
    for g, ch in G.items(): d[g] = np.array([corr(reg_of(P[:, ch, k].mean(1), row), s.Y) for k in range(22)])
    d["periodic"] = np.array([corr(reg_of(per[:, k], row), s.Y) for k in range(22)]); d["slope"] = corr(reg_of(-ab[1], row), s.Y); rows.setdefault(sub, []).append(d)
U = sorted(rows); A = np.array([np.mean([d["alert"] for d in rows[u]]) for u in U]); o = np.argsort(A); k = len(U) // 3
for g in ("all", "front", "back", "vertex", "periodic"):
    C = np.array([np.mean([d[g] for d in rows[u]], 0) for u in U])
    for j, nm in ((6, "global"), (5, "thalamus")):
        print(f"{g:9s}{nm:9s} rho  " + " ".join(f"{spearmanr(A, C[:, b, j])[0]:+.2f}" for b in range(15))); print(f"{'':18s} low  " + " ".join(f"{C[o[:k], b, j].mean():+.2f}" for b in range(15))); print(f"{'':18s} high " + " ".join(f"{C[o[-k:], b, j].mean():+.2f}" for b in range(15)))
print("bins start at Hz: " + " ".join(f"{1 + 2 * b:5d}" for b in range(15))); C = np.array([np.mean([d["slope"] for d in rows[u]], 0) for u in U]); print("steepness of the 1/f line: rho", [round(float(spearmanr(A, C[:, j])[0]), 2) for j in range(7)])
