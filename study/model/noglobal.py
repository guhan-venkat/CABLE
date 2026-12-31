"""Are the regions predicted beyond the signal of the whole brain, and does the order of the models stay?
    python noglobal.py SET OUT.json NAME=KIND:PATH ...        run it from the folder of the model; kinds as in versus.py
Within every scan the measured global signal is regressed out of the six measured regions, and every model's own prediction of the global signal out of its six predicted regions.
r per scan and region, mean of the six, scans averaged inside a person, then people. The first model is compared with every other one as in versus.py."""
import os, sys; sys.path[:0] = [os.getcwd()]
from versus import *
def less(x): x = zs(np.asarray(x, float)); g = x[:, 6:]; return x[:, :6] - g * (x[:, :6] * g).mean(0)
set_, out = sys.argv[1:3]; Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of(set_, ["cf2"])}; M = {a.split("=", 1)[0]: read(a.split("=", 1)[1], Y) for a in sys.argv[3:]}
ids = sorted(set.intersection(*[set(m) for m in M.values()])); U = sorted({person(n) for _, n in ids}); R = {}
for k, m in M.items():
    d = {}
    for s, n in ids: d.setdefault(person(n), {}).setdefault(n, []).append(corr(less(m[s, n]), less(Y[n])))
    R[k] = np.array([np.mean([np.mean(v, 0) for v in d[u].values()], 0) for u in U])
ci = lambda d: tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); a = next(iter(R)); print(set_, len(U), "people,", len(ids), "scans, six regions without the global signal")
for k, r in R.items():
    m = r.mean(1); print(f"  {k:12s} r {m.mean():.4f} [{m.mean() - ci(m):.4f}, {m.mean() + ci(m):.4f}]  above zero {(m > 0).sum()}/{len(m)}  " + " ".join(f"{t} {x:.3f}" for t, x in zip(SIG, r.mean(0))))
    if k != a: d = R[a].mean(1) - m; print(f"      {a} minus {k}: {d.mean():+.4f} [{d.mean() - ci(d):+.4f}, {d.mean() + ci(d):+.4f}]  p {flip(d):.5f}  better in {(d > 0).sum()}/{len(d)}")
json.dump(dict(set=set_, people=U, signals=SIG[:6], r={k: np.round(v, 5).tolist() for k, v in R.items()}), open(out, "w"))
