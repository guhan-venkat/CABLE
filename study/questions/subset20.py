"""How much the mean r of a model depends on which 20 of the 57 resting scans of ds003768 are scored (NVCode's paper scored 20 scans that it does not name).
    python subset20.py OUT.json NAME=KIND:PATH ...      from the folder of the model"""
import json, os, sys; sys.path[:0] = [os.getcwd()]
from versus import *
Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of("C3", ["cf2"])}; R = {}
for a in sys.argv[2:]:
    n, _, k = a.partition("="); P = read(k, Y); q = {}
    for (s, run), p in P.items(): q.setdefault(run, []).append(corr(p, Y[run]).mean())
    R[n] = {u: float(np.mean(v)) for u, v in q.items()}
runs = sorted(set.intersection(*[set(v) for v in R.values()])); g = np.random.default_rng(0); I = np.array([g.choice(len(runs), 20, replace=False) for _ in range(100000)]); out = dict(scans=len(runs), draws=len(I))
ppl = sorted({r.split("-")[0] for r in runs}); by = {p: [i for i, r in enumerate(runs) if r.split("-")[0] == p] for p in ppl}; two = [p for p in ppl if len(by[p]) == 2]; J = np.array([[i for p in g.choice(len(two), 10, replace=False) for i in by[two[p]]] for _ in range(100000)])
for n, v in R.items():
    x = np.array([v[r] for r in runs]); m = x[I].mean(1); w = x[J].mean(1); out[n] = dict(mean=float(x.mean()), low=float(np.quantile(m, .025)), high=float(np.quantile(m, .975)), max=float(m.max()), ten_people=[float(np.quantile(w, q)) for q in (.025, .975)], ten_people_max=float(w.max())); print(n, {k: (round(q, 4) if isinstance(q, float) else [round(z, 4) for z in q]) for k, q in out[n].items()})
json.dump(out, open(sys.argv[1], "w"))
