"""no heart: personal step against population weights, r inside the gaps"""
import sys; sys.path[:0] = ["/data/code/model19"]
from score_fill import *
set_, d = sys.argv[1:3]; runs = runs_of(set_, ["cf2"]); Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs}; B = load(d)
def arm(k): q = {}; [q.setdefault(person(n), []).append(np.mean([one(p, Y[n], 0, k, 2.1)[0] for p in v])) for n, v in B[k].items() if n in Y]; return {u: float(np.mean(v)) for u, v in q.items()}
for a in (10, 20, 40, 80):
    k = {k[2]: k for k in B if k[:2] == ("gap", a)}
    if "full" in k: x, y = arm(k["popn"]), arm(k["full"]); us = sorted(x); d_ = np.array([y[u] - x[u] for u in us]); h = tdist.ppf(.975, len(d_) - 1) * d_.std(ddof=1) / len(d_) ** .5; print(f"{set_} gap {a}: population weights {np.mean(list(x.values())):.4f}, personal {np.mean(list(y.values())):.4f}, {d_.mean():+.4f} [{d_.mean()-h:+.4f}, {d_.mean()+h:+.4f}] {(d_>0).sum()}/{len(us)}")
