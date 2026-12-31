"""Part O of the protocol: size against inputs.
    python score_sweep.py OUT.json ARR SWEEP SET=DIR[,DIR ...] ...       e.g. score_sweep.py size.json /data/sweep/arr /data/sweep/out C1a=/data/out/swap/C1a C3=/data/out/swap/C3 lodo=/data/lodo/run/pred/lodo,/data/lodo/run6/pred/lodo
ARR: arrays of sweep_export.py (measured signals, names and people of the tested scans). SWEEP: output of sweep.py. DIR: folders with the reference models maps_est, maps_mlp, morlet_est, morlet_mlp (one file per split; of two folders the later one only fills splits that the earlier one lacks).
r per scan and signal over volumes 12 on, mean of 7, scans averaged inside a person, people as units; t intervals, two-sided sign flips (100,000). `regions`: six regions, the global signal regressed out of both sides within the scan."""
import json, sys; from pathlib import Path
import numpy as np
from scipy.stats import t as tdist
rng = np.random.default_rng(0); zs = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-9); corr = lambda a, b: (zs(a) * zs(b)).mean(0)
less = lambda x: (lambda z: z[:, :6] - z[:, 6:] * (z[:, :6] * z[:, 6:]).mean(0))(zs(x))
def test(d):
    d = np.asarray(d, float); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); s = np.concatenate([np.abs((rng.choice([-1., 1.], (10000, len(d))) * d).mean(1)) for _ in range(10)])
    return dict(mean=float(d.mean()), low=float(d.mean() - h), high=float(d.mean() + h), up=int((d > 0).sum()), n=len(d), p=float((1 + (s >= abs(d.mean()) - 1e-12).sum()) / 100001))
line = lambda t, k=4: f"{t['mean']:+.{k}f} [{t['low']:+.{k}f}, {t['high']:+.{k}f}]  p {t['p']:.5f}  {t['up']}/{t['n']}"
size = lambda p, d, w: (p + 1) * 7 if d == 0 else (p + 1) * w + (d - 1) * (w + 1) * w + (w + 1) * 7
out, arr, sweep = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); R, W = {}, {}
for a in sys.argv[4:]:
    set_, dirs = a.split("="); Y, who = {}, {}
    for f in sorted((arr / set_).glob("*.npz")):
        z = np.load(f); st = z["start"]; y = z["y"]
        for i in np.flatnonzero(z["role"] == 2): k = (f.stem, str(z["names"][i])); Y[k] = y[st[i]:st[i + 1]].astype(float); who[k] = str(z["sub"][i])
    M = {d.name: [d] for d in sorted((sweep / set_).iterdir()) if d.is_dir()} if (sweep / set_).exists() else {}
    for name in ("maps_est", "maps_mlp", "morlet_est", "morlet_mlp"):
        F = [Path(d) / name for d in dirs.split(",") if (Path(d) / name).is_dir()]
        if F: M[name] = F
    for name, F in M.items():
        P = {}
        for d in F:
            for f in sorted(d.glob("*.npz")):
                if f.name.endswith(".tmp.npz"): continue
                z = np.load(f)
                for k in z.files:
                    if (f.stem, k) in Y: P.setdefault((f.stem, k), z[k])
        if set(P) != set(Y): print(f"{set_} {name}: {len(P)} of {len(Y)} scans, left out"); continue
        q = {}
        for k, p in P.items(): p = p[-len(Y[k]):].astype(float); q.setdefault(who[k], []).append((corr(p, Y[k]).mean(), corr(less(p), less(Y[k])).mean()))
        R.setdefault(name, {})[set_] = {f"{set_}:{u}": np.mean(v, 0).tolist() for u, v in sorted(q.items())}
        if "x" in name: d, w = map(int, name.split("_")[1].split("x")); W[name] = size(800 if name.startswith("maps") else 1040, d, w)
res = dict(weights=W, people=R, tests={})
for label, S in (("54 people", ("C1a", "C3")), ("136 people, whole sets left out", ("lodo",)), ("C1a", ("C1a",)), ("C3", ("C3",))):
    have = {n: {u: x for s in S for u, x in r[s].items()} for n, r in R.items() if all(s in r for s in S)}
    if "maps_est" not in have: continue
    U = sorted(have["maps_est"]); assert all(sorted(v) == U for v in have.values())
    for j, what in enumerate(("all seven signals", "regions")):
        v = {n: np.array([x[u][j] for u in U]) for n, x in have.items()}; T = res["tests"][f"{label}, {what}"] = {}; print(f"\n== {label}, {what} ({len(U)} people)")
        for inp in ("maps", "morlet"):
            nets = sorted([n for n in v if n.startswith(inp) and n in W], key=lambda n: W[n]); full = [n for n in nets if not n.endswith("0x0")]
            for n in [f"{inp}_est", f"{inp}_mlp"] + nets:
                if n in v: T[n] = dict(r=float(v[n].mean()), weights=W.get(n), **{"minus the linear model": test(v[n] - v[f"{inp}_est"])} if n != f"{inp}_est" and f"{inp}_est" in v else {}); print(f"  {n:16s} {W.get(n, 0):>12,} weights  r {v[n].mean():.4f}" + (f"   minus {inp}_est {line(T[n]['minus the linear model'])}" if n != f"{inp}_est" and f"{inp}_est" in v else ""))
            if len(full) == 12:
                x = np.log10([W[n] for n in full]); x = x - x.mean(); T[f"{inp}: slope per tenfold weights"] = t = test(sum(a * v[n] for a, n in zip(x, full)) / (x ** 2).sum()); print(f"  slope of r per tenfold number of weights, {inp}: {line(t)}")
                T[f"{inp}: mean of 12 networks minus linear"] = t = test(np.mean([v[n] for n in full], 0) - v[f"{inp}_est"]); print(f"  mean of the 12 networks minus {inp}_est: {line(t)}")
        both = [n[5:] for n in v if n.startswith("maps_") and n in W and not n.endswith("0x0") and "morlet_" + n[5:] in v]
        if len(both) == 12: T["maps minus Morlet, mean of 12 networks"] = t = test(np.mean([v["maps_" + a] - v["morlet_" + a] for a in both], 0)); print(f"  maps minus Morlet energies, mean of the 12 networks: {line(t)}"); T["maps minus Morlet, each"] = {a: test(v["maps_" + a] - v["morlet_" + a]) for a in both}; print("     each: " + ", ".join(f"{a} {t['mean']:+.3f}" for a, t in T["maps minus Morlet, each"].items()))
        if "maps_est" in v and "morlet_est" in v: T["maps minus Morlet, linear"] = t = test(v["maps_est"] - v["morlet_est"]); print(f"  maps minus Morlet energies, linear model: {line(t)}")
json.dump(res, open(out, "w"))
