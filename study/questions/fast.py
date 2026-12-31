"""Part P, question 2: how much of the prediction survives when only fast EEG is read, where little of the heartbeat artifact is left?
    python fast.py OUT.json ROOT=SET [ROOT=SET ...]      run it from the folder of the model; ROOT: output of ../swap/ablate.py with the variants base, above9, above13 (key nostate: weights that do not move with alertness)
all: mean of seven signals. regions: six regions, the global signal taken out of both sides. People as units, two-sided sign flip, t interval."""
import os, sys; sys.path[:0] = [os.getcwd()]
from cablea import *
from scipy.stats import t as tdist
rng = np.random.default_rng(0); less = lambda x: (lambda z: z[:, :6] - z[:, 6:] * (z[:, :6] * z[:, 6:]).mean(0))(zs(np.asarray(x, float))); res = {}
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); s = np.concatenate([np.abs((rng.choice([-1., 1.], (10000, len(d))) * d).mean(1)) for _ in range(10)]); return dict(mean=round(float(d.mean()), 4), low=round(float(d.mean() - h), 4), high=round(float(d.mean() + h), 4), up=int((d > 0).sum()), n=len(d), p=float((1 + (s >= abs(d.mean()) - 1e-12).sum()) / 100001))
V = {}
for a in [a for a in sys.argv[2:] if a.endswith(".json")]:
    for v, q in json.load(open(a))["people"].items(): V.setdefault(v, {}).update(q)
for a in [a for a in sys.argv[2:] if not a.endswith(".json")]:
    root, set_ = a.split("="); Y = {r["run"]: (r["sub"], r["Ynb"][FIRST:].astype(float)) for r in runs_of(set_, ["cf2"])}
    for v in ("base", "above9", "above13"):
        q = {}
        for f in sorted((Path(root) / v).glob("*.npz")):
            z = np.load(f)
            for k in z.files:
                if k.startswith("nostate|") and k[8:] in Y: s, y = Y[k[8:]]; p = z[k].astype(float); q.setdefault(f"{set_}:{s}", []).append((corr(p, y).mean(), corr(less(p), less(y)).mean()))
        assert sum(map(len, q.values())) == len(Y), (v, sum(map(len, q.values())), len(Y)); V.setdefault(v, {}).update({u: np.mean(x, 0).tolist() for u, x in q.items()})
sets = list(dict.fromkeys(u.split(":")[0] for u in V["base"]))
for S in ([sets] if len(sets) > 1 else []) + [[s] for s in sets]:
    U = sorted(u for u in V["base"] if u.split(":")[0] in S); T = res[" + ".join(S)] = {}
    for j, what in enumerate(("all", "regions")):
        v = {k: np.array([x[u][j] for u in U]) for k, x in V.items()}; b = v["base"]; T[what] = dict(base=float(b.mean()), **{k: dict(r=float(v[k].mean()), share=float(v[k].mean() / b.mean()), above_zero=ci(v[k]), change=ci(v[k] - b)) for k in ("above9", "above13")})
        print(f"{' + '.join(S)} {what}: all rhythms {b.mean():.4f} | " + " | ".join(f"{k} {v[k].mean():.4f} ({v[k].mean() / b.mean():.0%}), change {T[what][k]['change']}" for k in ("above9", "above13")))
json.dump(dict(people=V, tests=res), open(sys.argv[1], "w"))
