"""Every model with the heart added afterwards.
    python with_heart.py SET OUT.json ALONE_DIR NAME=KIND:PATH ...        run it from the folder of the model; kinds as in versus.py, ALONE_DIR = predictions of heart_alone.py for the same folds
The prediction of a model and that of the heart alone, each standardized inside the scan, are combined with two weights per signal. The weights are least squares fits on the predictions for all other people of the set.
r per scan and signal, mean of the seven, scans averaged inside a person, then people. Written for all models: r alone, r with the heart, gain, and the lead of the first model when all have the heart."""
import os, sys; sys.path[:0] = [os.getcwd()]
from versus import *
set_, out, alone = sys.argv[1:4]; Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of(set_, ["cf2"])}; H = {n: p for (_, n), p in read("cable:" + alone, Y).items()}; M = {a.split("=", 1)[0]: {n: p for (_, n), p in read(a.split("=", 1)[1], Y).items()} for a in sys.argv[4:]}
ids = sorted(set(H).intersection(*[set(m) for m in M.values()])); U = sorted({person(n) for n in ids}); ci = lambda d: tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); a = next(iter(M))
def by_person(R): return np.array([np.mean([R[n] for n in ids if person(n) == u], 0) for u in U])
D = {}
for m, P in M.items():
    X = {n: np.stack([zs(P[n]), zs(H[n])], 2) for n in ids}; S = {u: 0 for u in U}; C = {u: 0 for u in U}          # per person: sums of squares and products, signal by signal
    for n in ids: x, y = X[n], zs(Y[n]); u = person(n); S[u] = S[u] + np.einsum("tja,tjb->jab", x, x); C[u] = C[u] + np.einsum("tja,tj->ja", x, y)
    T, V = sum(S.values()), sum(C.values()); w = {u: np.linalg.solve(T - S[u], (V - C[u])[..., None])[..., 0] for u in U}
    r0, r1 = by_person({n: corr(P[n], Y[n]) for n in ids}), by_person({n: corr(np.einsum("tja,ja->tj", X[n], w[person(n)]), Y[n]) for n in ids}); D[m] = dict(alone=r0.round(5).tolist(), with_heart=r1.round(5).tolist(), weights=np.mean(list(w.values()), 0).round(3).tolist())
h = by_person({n: corr(H[n], Y[n]) for n in ids}); print(set_, len(U), "people,", len(ids), f"scans; the heart alone {h.mean():.4f}"); first = np.array(D[a]["with_heart"]).mean(1)
for m, d in D.items():
    x, y = np.array(d["alone"]).mean(1), np.array(d["with_heart"]).mean(1); g = y - x; s = f"  {m:10s} {x.mean():.4f} -> with the heart {y.mean():.4f}, gain {g.mean():+.4f} [{g.mean() - ci(g):+.4f}, {g.mean() + ci(g):+.4f}] {(g > 0).sum()}/{len(g)}"
    if m != a: q = first - y; s += f" | {a} minus it, both with the heart {q.mean():+.4f} [{q.mean() - ci(q):+.4f}, {q.mean() + ci(q):+.4f}] p {flip(q):.5f} {(q > 0).sum()}/{len(q)}"
    print(s)
json.dump(dict(set=set_, people=U, signals=SIG, heart_alone=h.round(5).tolist(), models=D), open(out, "w"))
