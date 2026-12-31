"""A second, much simpler model with nothing in common with CABLE but the log band power: does the other day still help?
Features: log power (v26_cf2) averaged to 5 bands x 8 regions, each run detrended (line) and scaled over the whole run, read through three bumps (3, 6 and 10 s before the volume, SD 1.5 s): 120 regressors.
Population: ridge on all other people. Personal: ridge towards the population weights on the person's other day. Both penalties are picked on the other people only (for the personal one: the other two-day people, each predicted by weights fitted without them and without the test person).
python simple.py [SHIFT list in volumes]"""
import sys, numpy as np, json
from engine import *
CH = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fpz Fz Cz Pz POz Oz FT9 FT10 TP9 TP10".split(); REG = ["Fp1 Fp2 Fpz", "F3 F4 Fz", "F7 F8 FT9 FT10", "C3 C4 Cz", "T7 T8", "P3 P4 Pz", "P7 P8 TP9 TP10", "O1 O2 Oz POz"]; BAND = [(0, 1), (1, 3), (3, 6), (6, 14), (14, 22)]
zf = np.load(f"{C3}/{RUNS[0]}.npz"); assert [str(c) for c in zf["channels"]] == CH, list(zf["channels"])
def feats(r):
    x = np.load(f"{C3}/{r}.npz")["v26_cf2"].astype(float); ok = np.isfinite(x).all(1); t = np.arange(len(x)); x = np.stack([np.interp(t, t[ok], c[ok]) for c in x.T], 1).reshape(len(x), 26, 22); f = np.stack([x[:, [CH.index(c) for c in g.split()]][:, :, a:b].mean((1, 2)) for g in REG for a, b in BAND], 1); C = np.c_[np.ones(len(t)), t / len(t)]; f = f - C @ np.linalg.lstsq(C, f, rcond=None)[0]; return np.clip(f / f.std(0), -4, 4)
FE = {r: feats(r) for r in RUNS}
def design3(r, shift):
    n = len(Y0[r]); tv = (np.arange(12, 12 + n) + shift) * 2.1; tb = np.arange(len(FE[r])) * .8 + .8 - 1.0      # centre of the 2 s window that ends with the bin
    X = []
    for d in (3, 6, 10): W = np.exp(-.5 * ((tv[:, None] - d - tb[None]) / 1.5) ** 2); X.append(W @ FE[r] / (W.sum(1, keepdims=True) + 1e-9))
    X = np.concatenate(X, 1); return X - X.mean(0)
def run(shift=0, verbose=True):
    X = {r: design3(r, shift) for r in RUNS}; Y = {r: std(Y0[r]) for r in RUNS}; I = np.eye(120); people = sorted({who(r) for r in RUNS}); S = {r: (X[r].T @ X[r], X[r].T @ Y[r]) for r in RUNS}; tot = {q: [sum(S[r][k] for r in RUNS if who(r) == q) for k in (0, 1)] for q in people}; GL, G2 = [100., 1000., 1e4, 1e5], [100., 300., 1000., 3000., 1e4, 3e4]
    def w_(out, lam): return np.linalg.solve(sum(tot[q][0] for q in people if q not in out) + lam * I, sum(tot[q][1] for q in people if q not in out))
    def pers(w, K, l2): A = sum(S[j][0] for j in K); b = sum(S[j][1] for j in K); return w + np.linalg.solve(A + l2 * I, b - A @ w)
    def score(q, d, w, l2=None, donor=None):
        a, b = [], []
        for i in day_of(q, d):
            K = [j for j in day_of(donor or q, 1 - d) if ok_pair(i, j)]
            if not K: continue
            a.append(r7(X[i] @ w, Y[i]))
            if l2: b.append(r7(X[i] @ pers(w, K, l2), Y[i]))
        return np.mean(a), (np.mean(b) if l2 else None)
    out = {d: {a: [] for a in ("pop", "day", "sham")} for d in (1, 0)}; picks = []
    for p in TESTED:
        rest = [q for q in people if q != p]; lam = max(GL, key=lambda l: np.mean([np.mean([r7(X[r] @ w, Y[r]) for r in RUNS if who(r) == q]) for q in rest for w in [w_({p, q}, l)]])); W = {q: w_({p, q}, lam) for q in TESTED if q != p}; l2 = max(G2, key=lambda l: np.mean([score(q, d, W[q], l)[1] for q in W for d in (0, 1)])); picks.append((lam, l2)); w = w_({p}, lam)
        for d in (1, 0):
            a, b = score(p, d, w, l2); out[d]["pop"].append(a); out[d]["day"].append(b); out[d]["sham"].append(np.mean([score(p, d, W[q], l2, donor=q)[1] - score(p, d, W[q])[0] for q in W]))      # sham: mean over the 15 other donors, each against the population model without that donor
    for d in (1, 0): o = {a: np.array(v) for a, v in out[d].items()}; print(f"shift {shift:+d}: simple model, day {d + 1}: population {o['pop'].mean():.4f}, with own other day {o['day'].mean():.4f}, gain {line(o['day'] - o['pop'])} | another person's day {line(o['sham'])} | own minus other {line(o['day'] - o['pop'] - o['sham'])}", flush=True)
    if verbose: print("penalties picked (population, personal):", picks); print("gain per person, day 2:", dict(zip(TESTED, np.round(np.array(out[1]["day"]) - np.array(out[1]["pop"]), 3).tolist())))
    return out
if __name__ == "__main__":
    for s in ([int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0]): run(s, s == 0)
