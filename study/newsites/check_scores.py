"""H1 and H2 scored a second time without score.py's code or its target files: targets from the network arrays (y65 of UnEBOLT's loader) instead of the UCL cache, numpy's corrcoef, plain loops.
Also r when the prediction is moved against the scan by -4 to +4 volumes: the largest value should be at 0.   python check_scores.py h1|h2|h3 PRED RESULT.json
h3: targets are Ynb of the feature files (EVIDENCE, FOLDS as for cablea.py), not the meta files of lodo.py; also the people behind every network against lodo.py's split."""
import json, sys
import numpy as np
h, root, js = sys.argv[1:4]; J = json.load(open(js)); seven = [59, 44, 57, 53, 24, 46, 64]; Y = {}
if h == "h3":
    sys.path[:0] = ["/data/code/lodo", "/data/newsites/model", "/data/code/swap"]
    from cablea import source
    import lodo
    T = {f"{d}:{r['run']}": r["Ynb"][12:].astype(float) for d in ("nb", "rest", "dg", "ucl", "nat") for r in source(d, ["cf2"])}; I = lodo.Inputs("/data/lodo/run", "maps", ["nb", "rest", "dg", "ucl", "nat"]); S = lodo.splits(I, "lodo"); P = {k: {} for k in ("linear (CABLE's estimator)", "SIREN on the maps", "SPaRCNet on the maps")}; same = 0
    for d, (tr, va, te) in S.items():
        P["linear (CABLE's estimator)"].update(np.load(f"/data/lodo/run/pred/lodo/maps_est/{d}.npz"))
        for n, k in (("siren", "SIREN on the maps"), ("sparcnet", "SPaRCNet on the maps")):
            P[k].update(np.load(f"{root}/nets_h3/{n}_m01/h3_{d}.npz")); q = np.mean([np.load(f"{root}/nets_h3/{n}_m01_s{s}/h3_{d}.npz")[I.name[te[0]]] for s in (42, 2026, 114514)], 0); assert np.abs(q - P[k][I.name[te[0]]]).max() < 1e-6
            for s in (42, 2026, 114514): j = json.load(open(f"{root}/nets_h3/{n}_m01_s{s}/h3_{d}.json")); assert (j["fitted_on"], j["stopped_on"]) == ([I.name[i] for i in tr], [I.name[i] for i in va]) and (j["settings"]["lr"], j["settings"]["drop"], j["settings"]["wd"]) == ((3e-4, .3, 2.) if n == "siren" else (1e-2, 0., .5)); same += 1
    print(same, "networks: training and stopping scans are those of lodo.splits, settings those for maps, averages are the mean of three seeds"); R = {}
    for k, q in P.items():
        m = {}
        for s in range(-4, 5):
            v = {}
            for n, y in T.items(): L = len(y); a, b = q[n][max(0, -s):L - max(0, s)], y[max(0, s):L - max(0, -s)]; v.setdefault(n.split("-scan")[0], []).append(np.mean([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(7)]))
            m[s] = np.mean([np.mean(x) for x in v.values()])
        old = np.mean(np.mean(J["r"][k], 1)); print(f"{k:30s} again {m[0]:.4f}  score.py {old:.4f}  difference {abs(m[0] - old):.1e} | moved by volumes: " + " ".join(f"{s:+d} {v:.3f}" for s, v in m.items()) + f" | best at {max(m, key=m.get):+d}")
    sys.exit()
for p in J["people"]: z = np.load(f"/data/evidence/ucl/arr/{p[4:]}-scan01.npz"); Y[p] = z["y65"][:, z["seven"]].astype(float); assert list(z["seven"]) == seven
c = np.load(f"{root}/cable_{h}/ucl.npz"); P = {"CABLE": {p: c[f"nostate|{p}-scan01"] for p in Y}}
for k, f in {"MEL network, scaled by training people": f"mel/{h}_mlp_train", "MEL network, running scaling": f"mel/{h}_mlp_runz", "MEL ridge, scaled by training people": f"mel/{h}_ridge_train", "MEL ridge, running scaling": f"mel/{h}_ridge_runz", "SIREN": f"nets/siren/new_{h}", "SPaRCNet": f"nets/sparcnet/new_{h}"}.items():
    try: z = np.load(f"{root}/{f}.npz"); P[k] = {p: z[f"{p}-scan01"] for p in Y}
    except FileNotFoundError: print("no file for", k)
try: z = np.load(f"{root}/une/h1.npz"); P["UnEBOLT"] = {p: z[f"test|{p[4:]}-scan01|p"][np.isin(z[f"test|{p[4:]}-scan01|sel"], np.arange(12, 299))][:, seven] for p in Y} if h == "h1" else None
except FileNotFoundError: pass
P = {k: v for k, v in P.items() if v}
for k, q in P.items():
    r = {s: [] for s in range(-4, 5)}
    for p, y in Y.items():
        for s in r:
            a, b = (q[p][max(0, -s):287 - max(0, s)], y[12:][max(0, s):287 - max(0, -s)]); r[s].append(np.mean([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(7)]))
    old = np.mean(np.mean(J["r"][k], 1)); m = {s: np.mean(v) for s, v in r.items()}; best = max(m, key=m.get)
    print(f"{k:42s} again {m[0]:.4f}  score.py {old:.4f}  difference {abs(m[0] - old):.1e} | moved by volumes: " + " ".join(f"{s:+d} {v:.3f}" for s, v in m.items()) + f" | best at {best:+d}")
