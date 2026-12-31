"""Reviewer's rebuild, step 1: EEG feature caches -> component scores of every run in every fold, written from jne/model/SPEC.md sections 1 to 3 (points 1 to 4).
Nothing imported from the reviewed code.      python scores.py MEMBER [MEMBER ...]       writes /data/rev/Z/{member}.npz with fold|run -> rows x 40"""
import json, os, sys, time
import numpy as np
from scipy.signal import butter, lfilter
from scipy.linalg import eigh
C3 = "/data/nat/cache3"; U = json.load(open("/data/code2/jne/twoday/runs_used.json")); RUNS = sorted(U["runs"]); TESTED = sorted(U["days"])
FAM = {"m01": ("fa_cf2", "rc_cc7_2"), "m02": ("fa_cf2", "ea_cc7_2"), "m03": ("ea_cf2", "rc_cc7_2"), "m04": ("fa_cf4", "rc_cc7_4"), "m05": ("fa_cf2_s2",), "m06": ("ea_cf2", "ea_cc7_2"), "m07": ("fa1_cf4",), "m08": ("ea_cf4", "ea_cc7_4"), "m09": ("cf2", "cc7_2"), "m10": ("cf4", "cc7_4"), "m11": ("cf2",), "m12": ("cc7_2",)}
who = lambda r: r.split("-scan")[0]
def folds():
    """six folds: the tested people sorted, every sixth together. Everything of these people is out of the training set"""
    return {k: set(TESTED[k::6]) for k in range(6)}
def running(x):
    n = np.arange(1, len(x) + 1)[:, None]; m = np.cumsum(x, 0) / n; s = np.sqrt(np.maximum(np.cumsum(x * x, 0) / n - m * m, 0)); s[:2] = 1; o = (x - m) / (s + 1e-9); o[:2] = 0; return o
def carry(x):
    f = np.isfinite(x); i = np.maximum.accumulate(np.where(f, np.arange(len(x))[:, None], 0), 0); o = np.take_along_axis(x, i, 0); o[np.cumsum(f, 0) == 0] = 0; return o
def features(r, fams):
    z = np.load(f"{C3}/{r}.npz"); ok = np.isfinite(z["v26_cf2"]).all(1); B = []; b, a = butter(2, .002 / .625, "high")
    for f in fams: x = z["v26_" + f].astype(np.float64); x[~ok] = np.nan; B.append(running(lfilter(b, a, running(carry(x)), axis=0)))
    if len(B) == 2: B[1] = B[1] * np.sqrt(B[0].shape[1] / B[1].shape[1])
    return np.concatenate(B, 1).astype(np.float32), ok
def score(x, mu, V, lam):
    R = (x - mu) @ V; n = np.arange(1, len(R) + 1)[:, None]; m = np.cumsum(R, 0) / n; v = np.maximum(np.cumsum(R * R, 0) / n - m * m, 0); s = np.sqrt((1000 * lam + n * v) / (1000 + n)); z = (R - m) / (s + 1e-9); z[:2] = 0; return np.clip(z, -3, 3) * np.sqrt(lam / lam[0])
if __name__ == "__main__":
    os.makedirs("/data/rev/Z", exist_ok=True)
    for m in sys.argv[1:]:
        if os.path.exists(f"/data/rev/Z/{m}.npz"): continue
        t = time.time(); X, OK = {}, {}
        for r in RUNS: X[r], OK[r] = features(r, FAM[m])
        print(m, "features", round(time.time() - t), "s", flush=True); F = folds(); grp = lambda q: next((k for k in F if q in F[k]), -1); D = X[RUNS[0]].shape[1]
        S, s1, N = {k: np.zeros((D, D)) for k in range(-1, 6)}, {k: np.zeros(D) for k in range(-1, 6)}, dict.fromkeys(range(-1, 6), 0)
        for g in range(-1, 6):                                                      # cross products per group of people, so a fold is the total minus its own group
            for r in RUNS:
                if grp(who(r)) == g: x = X[r][OK[r]].astype(np.float64); S[g] += x.T @ x; s1[g] += x.sum(0); N[g] += len(x)
        print(m, "cross products", round(time.time() - t), "s", flush=True); o = {}
        for k in range(6):
            tr = [g for g in range(-1, 6) if g != k]; n = sum(N[g] for g in tr); mu = sum(s1[g] for g in tr) / n; C = sum(S[g] for g in tr) - n * np.outer(mu, mu); w, V = eigh(C, subset_by_index=[D - 40, D - 1]); lam, V = w[::-1] / n, V[:, ::-1]
            for r in RUNS: o[f"{k}|{r}"] = score(X[r].astype(np.float64), mu, V, lam).astype(np.float32)
            print(m, "fold", k, "people out", sorted(F[k]), round(time.time() - t), "s", flush=True)
        np.savez(f"/data/rev/Z/{m}.part.npz", **o); os.replace(f"/data/rev/Z/{m}.part.npz", f"/data/rev/Z/{m}.npz"); del X, S, o
    print("DONE", flush=True)
