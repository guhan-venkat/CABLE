"""S3: g and lambda fixed once, as picked most often on the development people, against the choice inside the training people of every split. No new fit: every setting is stored in the parts files of cablea.py.
    python fixed.py SET OUT.json CABLE_DIR DEV_DIR [members: all|m01]"""
import sys, os; sys.path.insert(0, os.environ.get("MODEL", "/data/code/model30"))
from versus import *
from collections import Counter
set_, out, d, dev = sys.argv[1:5]; ms = None if len(sys.argv) < 6 or sys.argv[5] == "all" else sys.argv[5].split(","); runs = runs_of(set_, ["cf2"]); Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs}; key = lambda q: (q["g"], q["lam"])
pick = [json.loads(str(np.load(f)["picked"])) for f in sorted(Path(dev).glob("*.npz"))]; C = Counter(key(q) for q in pick); best = C.most_common(1)[0][0]; j = [key(s) for s in GRID].index(best); P0 = [json.loads(str(np.load(f)["picked_nostate"])) for f in sorted(Path(dev).glob("*.npz"))]; b0 = Counter(key(q) for q in P0).most_common(1)[0][0]; j0 = [key(s) for s in GRID].index(b0)
R = {}; ins = Counter()
for f in sorted(Path(d).glob("*.npz")):
    z = np.load(f); parts = [np.load(p) for p in sorted(Path(d).glob(f"parts/{f.stem}__m*.npz")) if not ms or p.stem.split("__")[1] in ms]; assert len(parts) in (1, 12), (f, len(parts)); ins[key(json.loads(str(z["picked"])))] += 1
    for k in [k for k in z.files if k.startswith("ens|")]:
        n = k.split("|")[1]; y = Y[n]
        if n not in Y: continue
        a = {"inner choice": z[k], "fixed": np.mean([p[f"te|{j}|{n}"] for p in parts], 0), "inner choice, g 0": z[f"nostate|{n}"], "fixed, g 0": np.mean([p[f"te|{j0}|{n}"] for p in parts], 0)}
        for m, p in a.items(): R.setdefault(m, {}).setdefault(person(n), []).append(corr(p[-len(y):].astype(float), y)[:7])
U = sorted(R["fixed"]); V = {m: np.array([np.mean([x.mean() for x in r[u]]) for u in U]) for m, r in R.items()}
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+.4f} [{d.mean() - h:+.4f}, {d.mean() + h:+.4f}] {(d > 0).sum()}/{len(d)}"
print(set_, "development picks", dict(C), "-> fixed g, lambda", best, "| g 0:", b0, "| inner choices here", dict(ins)); print("  ", {m: round(float(v.mean()), 4) for m, v in V.items()}, "| fixed minus inner", ci(V["fixed"] - V["inner choice"]), "| g 0:", ci(V["fixed, g 0"] - V["inner choice, g 0"]))
json.dump(dict(set=set_, fixed=best, fixed_g0=b0, development=[[*k, v] for k, v in C.items()], inner=[[*k, v] for k, v in ins.items()], people=U, r={m: v.round(5).tolist() for m, v in V.items()}), open(out, "w"))
