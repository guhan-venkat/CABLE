"""Part AB: accuracy of the single linear model for penalties below the values offered.   python score_penalty.py OUT_JSON      (after lam_edge.sh)
For every set: r per test scan and signal, mean of seven, scans inside a person, people; each penalty against 1000, and the penalty picked by leaving out training people."""
import json, os, sys; from pathlib import Path; import numpy as np; from scipy.stats import t as T
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model31")]; import cablea as C
O = Path.home() / "lam"; LAM = [30., 100., 300., 1000., 3000.]; res = {}
def zs(x): return (x - x.mean(0)) / (x.std(0) + 1e-9)
for name, folder in (("natview", O / "nat_ev/bridge009/ds003768/cache3"), ("ds003768", Path("/sleep/evidence4/bridge009/ds003768/cache3")), ("ds000116", Path("/data/ev116/bridge009/ds000116/cache3"))):
    d = O / {"natview": "nat", "ds003768": "rest", "ds000116": "odd"}[name]; parts = sorted((d / "parts").glob("*.npz"))
    if not parts or not (d / f"{parts[-1].stem.split('__')[0]}.npz").exists(): print(name, "not complete"); continue
    Y, R = {}, {}; picked = []
    for p in parts:
        z, c = np.load(p), np.load(d / f"{p.stem.split('__')[0]}.npz"); j0 = LAM.index(json.loads(str(c["picked_nostate"]))["lam"]); picked.append(LAM[j0])
        for k in z.files:
            kind, j, run = k.split("|")
            if kind != "te": continue
            if run not in Y: Y[run] = zs(np.load(folder / f"{run}.npz")["Ynb"][C.FIRST:].astype(float))
            r = float((zs(z[k].astype(float)) * Y[run]).mean(0).mean()); R.setdefault(LAM[int(j)], {})[run] = r
            if int(j) == j0: R.setdefault("picked", {})[run] = r
    def people(x): q = {}; [q.setdefault(k.split("-scan")[0], []).append(v) for k, v in x.items()]; return np.array([np.mean(q[u]) for u in sorted(q)])
    V = {k: people(x) for k, x in R.items()}; n = len(V[1000.]); h = lambda x: T.ppf(.975, n - 1) * x.std(ddof=1) / n ** .5
    res[name] = dict(people=n, runs=len(Y), r={str(k): round(v.mean(), 4) for k, v in V.items()}, picked=picked, minus_1000={str(k): [round(float((v - V[1000.]).mean()), 4), round(float((v - V[1000.]).mean() - h(v - V[1000.])), 4), round(float((v - V[1000.]).mean() + h(v - V[1000.])), 4), int((v > V[1000.]).sum())] for k, v in V.items() if k != 1000.})
    print(name, json.dumps(res[name]))
json.dump(res, open(sys.argv[1], "w"), indent=1)
