"""Hidden stretches of 10 or 20 volumes in the six regions without the global signal (a reader's question).   python gap_regions.py SET OUT.json with=DIR [without=DIR] fmri=DIR      run it from the folder of the model
r inside each pass over all hidden volumes, as in ../model/score_final.py; `regions`: the measured global signal regressed out of the measured regions and each estimate's own global signal out of its regions, inside the pass."""
import os, sys; sys.path[:0] = [os.getcwd()]
from score_fill import *
rng = np.random.default_rng(0); less = lambda x: (lambda z: z[:, :6] - z[:, 6:] * (z[:, :6] * z[:, 6:]).mean(0))(zs(np.asarray(x, float)))
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); s = np.concatenate([np.abs((rng.choice([-1., 1.], (10000, len(d))) * d).mean(1)) for _ in range(10)]); return dict(mean=round(float(d.mean()), 4), low=round(float(d.mean() - h), 4), high=round(float(d.mean() + h), 4), up=int((d > 0).sum()), n=len(d), p=float((1 + (s >= abs(d.mean()) - 1e-12).sum()) / 100001))
set_, out, D = sys.argv[1].replace("~", ":"), sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]); Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs_of(set_, ["cf2"])}; P = {k: load(v) for k, v in D.items()}; res = {}
for q in (10, 20):
    V = {}
    for name, p in P.items():
        k = ("gap", q, "joint" if name == "fmri" else "fin", "-")
        if k not in p: continue
        for n, v in p[k].items():
            x = np.mean(v, 0); y = Y[n]
            for b in (0, 1):
                m = np.isfinite(x[:, 0]) & ((np.arange(len(y)) // q) % 2 == b); V.setdefault(name, {}).setdefault(person(n.split(":")[-1]), []).append((corr(x[m], Y[n][m]).mean(), corr(less(x[m]), less(Y[n][m])).mean()))
    U = sorted(set.intersection(*[set(v) for v in V.values()])); v = {a: np.array([np.mean(b[u], 0) for u in U]) for a, b in V.items()}
    for j, what in enumerate(("seven signals", "regions")): T = {f"with minus {a}": ci(v["with"][:, j] - v[a][:, j]) for a in v if a != "with"}; res[f"{q}|{what}"] = dict(people=U, r={a: b[:, j].round(5).tolist() for a, b in v.items()}, tests=T); print(f"{set_} gaps of {q}, {what} ({len(U)}): " + ", ".join(f"{a} {b[:, j].mean():.3f}" for a, b in v.items()) + " | " + " | ".join(f"{a} {t}" for a, t in T.items()))
json.dump(res, open(out, "w"))
