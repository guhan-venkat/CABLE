"""Where does the heart's r of .35 on ds003768 come from? Own small ridge, 11 folds, beats read from the files; every variant with the same code."""
import numpy as np, sys, json
from pathlib import Path
from scipy.stats import t as tdist
sys.path[:0] = ["/data/code/model14"]
from cablea import runs_of, FIRST
E = Path("/data/eeg2b/rest"); R = runs_of("C3", ["cf2"]); SUBS = sorted({r["sub"] for r in R}); FO = {s: i % 11 for i, s in enumerate(SUBS)}
def series(run, tr, n):
    s, k = run.split(":")[-1].split("-scan"); z = np.load(E / f"sub-{s[3:]}_run-{int(k)}.npz", allow_pickle=True); p = np.sort(z["rpeaks"].astype(float)) - float(np.asarray(z["trig"])[0]); rr = np.diff(p); t = p[1:]
    m = int(np.ceil(n * tr / .8)) + 12; hr, sd = np.full(m, np.nan), np.full(m, np.nan)
    for i in range(m):
        b = (i + 1) * .8; q = (t > b - 12) & (t <= b)
        if q.sum() >= 4: hr[i], sd[i] = 60 / rr[q][-4:].mean(), rr[q].std()
    for x in (hr, sd): ok = np.isfinite(x); x[:] = x[np.maximum.accumulate(np.where(ok, np.arange(m), np.argmax(ok)))]
    return np.c_[hr, sd, np.log(sd + .005)]
z1 = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-9)
def lags(x, tr, n, lo, hi):     # lags lo..hi in steps of .8 s before the volume's trigger; negative = after it
    end = np.floor(np.arange(n) * tr / .8 + 1e-6).astype(int) - 1; idx = np.clip(end[:, None] - np.arange(lo, hi)[None], 0, len(x) - 1); return x[idx].reshape(n, -1)[FIRST:]
D = [(r["run"], r["sub"], r["tr"], z1(r["Ynb"][FIRST:].astype(float)), series(r["run"], r["tr"], len(r["Ynb"])), len(r["Ynb"])) for r in R]
def ci(v): v = np.asarray(v); h = tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return f"{v.mean():+.3f} [{v.mean()-h:+.3f}, {v.mean()+h:+.3f}] {int((v>0).sum())}/{len(v)}"
def run(cols, lo, hi, order=0, lam=300., swap=False, drift=None):
    X = {}
    for n, s, tr, y, x, k in D:
        q = z1(x[:, cols]) if order == 0 else z1(np.r_[np.zeros((1, len(cols))), np.diff(x[:, cols], axis=0)]); X[n] = z1(lags(q, tr, k, lo, hi))
    out = {}
    for f in range(11):
        tr_ = [d for d in D if FO[d[1]] != f]; A = sum(X[d[0]].T @ X[d[0]] for d in tr_); b = sum(X[d[0]].T @ d[3] for d in tr_); W = np.linalg.solve(A + lam * np.eye(len(A)), b)
        for d in D:
            if FO[d[1]] == f: out[d[0]] = X[d[0]] @ W
    N = [d[0] for d in D]; sub = {d[0]: d[1] for d in D}; Y = {d[0]: d[3] for d in D}; r = {}
    for n in N:
        p = out[n] if not swap else out[next(m for m in N[N.index(n) + 1:] + N if sub[m] != sub[n])]; r.setdefault(sub[n], []).append([np.corrcoef(p[:, j], Y[n][:, j])[0, 1] for j in range(7)])
    return np.array([np.mean(r[s], 0) for s in sorted(r)]), W
for name, a in {"heart rate + spread, 24 s before to 4 s after (the control)": ([0, 1], -5, 30), "same, past only": ([0, 1], 0, 30), "heart rate, past only": ([0], 0, 30), "spread, past only": ([1], 0, 30), "heart rate, past and 4 s after": ([0], -5, 30), "change of heart rate, past only": ([0], 0, 30, 1)}.items():
    r, W = run(*a); s, _ = run(*a, swap=True); print(f"{name:58s} {ci(r.mean(1))} | global {r[:, 6].mean():.3f} thalamus {r[:, 5].mean():.3f} | swapped person {s.mean():+.3f}")
r, W = run([0], 0, 30); w = W[:, 6]; print("weights on heart rate for the global signal, by seconds before the volume:", " ".join(f"{.8 * i:.0f}s {w[i]*1000:+.0f}" for i in range(0, 30, 3)))
