"""Exploration: what the heart predicts in new people, and what it adds to a model's predictions.
    python heart_dev.py SET NAME=KIND:PATH ...        kinds as in versus.py; the first model is tested with every set of heart features, all models with heart rate and spread
Past only: lags .8 to 24 s before the volume, running scaling. Ridge on the other people (one left out; 11 groups for C3), penalty picked inside them. Both predictions are z-scored per scan and joined with weights per signal
that are learned from the other people's out-of-sample predictions, the same way for every model. NeuroBOLT: the 17 development people only, unless ALL=1 (after part G was read)."""
from heart import *
from scipy.stats import t as tdist
import versus
set_ = sys.argv[1]; runs = [r for r in runs_of(set_, ["cf2"]) if os.environ.get("ALL") or not (r["set"] == "nb" and r["sub"] in HELD)]; Bl = lag_basis(); sub = [r["sub"].replace("sleep_", "") for r in runs]; U = sorted(set(sub)); K = 11 if len(U) > 20 else len(U); fold = {u: i % K for i, u in enumerate(U)}; I = range(len(runs))
Y = [zs(r["Ynb"][FIRST:].astype(float)) for r in runs]; HR = [rows(r) for r in runs]; VR = [vols(r) for r in runs]
def ci(v): v = np.asarray(v); h = tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return f"{v.mean():+.4f} [{v.mean()-h:+.4f}, {v.mean()+h:+.4f}] {int((v>0).sum())}/{len(v)}"
def people(f): o = {}; [o.setdefault(sub[i], []).append(f(i)) for i in I]; return np.array([np.mean(o[u]) for u in U])
def res(u, B): B = np.c_[np.ones(len(u)), B]; return u - B @ np.linalg.lstsq(B, u, rcond=None)[0]
def partial(a, b): return people(lambda i: np.mean([corr(res(a[i][:, [j]], b[i][:, [j]]), res(Y[i][:, [j]], b[i][:, [j]]))[0] for j in range(7)])).mean()
def fit(cols):
    X = maps(dict(enumerate(HR)), list(I), list(I), VR, cols=cols); S = [(X[i] - X[i].mean(0)).T @ (X[i] - X[i].mean(0)) for i in I]; B = [(X[i] - X[i].mean(0)).T @ Y[i] for i in I]; out = {}
    for k in range(K):
        tr = [i for i in I if fold[sub[i]] != k]; A, b = sum(S[i] for i in tr), sum(B[i] for i in tr); sc = {}
        for lam in (1e2, 1e3, 3e3, 1e4, 3e4):
            v = []
            for u in sorted({sub[i] for i in tr})[::2 if K == 11 else 1]: ii = [i for i in tr if sub[i] == u]; w = np.linalg.solve(A - sum(S[i] for i in ii) + lam * np.eye(len(A)), b - sum(B[i] for i in ii)); v.append(np.mean([corr(X[i] @ w, Y[i]).mean() for i in ii]))
            sc[lam] = np.mean(v)
        w = np.linalg.solve(A + max(sc, key=sc.get) * np.eye(len(A)), b); out |= {i: zs(X[i] @ w) for i in I if fold[sub[i]] == k}
    return out
def stack(C, P):
    o = {i: np.zeros_like(Y[i]) for i in I}
    for u in U:
        tr = [i for i in I if sub[i] != u]
        for j in range(7):
            w = np.linalg.lstsq(np.concatenate([np.c_[C[i][:, j], P[i][:, j]] for i in tr]), np.concatenate([Y[i][:, j] for i in tr]), rcond=None)[0]
            for i in I:
                if sub[i] == u: o[i][:, j] = np.c_[C[i][:, j], P[i][:, j]] @ w
    return o
r = lambda P: people(lambda i: corr(P[i], Y[i]).mean()); M = {}; YY = {x["run"]: y for x, y in zip(runs, Y)}
for a in sys.argv[2:]:
    n, kind = a.split("=", 1); q = {}
    for (s, k), p in ((x, p) for x, p in versus.read(kind, YY).items() if not str(x[0]).startswith("c1b")): q.setdefault(k, []).append(zs(np.asarray(p, float)))
    if all(x["run"] in q for x in runs): M[n] = {i: np.mean(q[x["run"]], 0) for i, x in enumerate(runs)}
    else: print(n, "has only", len(q), "of", len(runs), "scans, left out")
C = M[next(iter(M))]; c = r(C); print(set_, len(runs), "runs", len(U), "people |", next(iter(M)), ci(c))
for nm, cols in {"rate": (0,), "rate + spread": (0, 1), "size of R wave": (2,), "spread of size": (3,), "all four": (0, 1, 2, 3)}.items():
    P = fit(cols); t = r(stack(C, P)); print(f"{nm:16s} alone {ci(r(P))} | {next(iter(M))} beyond it {partial(C, P):.3f} | it beyond {partial(P, C):.3f} | together {t.mean():.4f}, gain {ci(t - c)}", flush=True)
P = fit((0, 1)); best = r(stack(C, P)); print("\nheart rate and spread added to every model")
for n, Q in M.items(): a, t = r(Q), r(stack(Q, P)); print(f"{n:12s} alone {a.mean():.4f} | with the heart {t.mean():.4f}, gain {ci(t - a)} | {next(iter(M))} with the heart minus this one with the heart {ci(best - t)}", flush=True)
