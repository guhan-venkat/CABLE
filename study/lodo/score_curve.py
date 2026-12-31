"""Part H4: accuracy in new people against the number of training people.   python score_curve.py OUT SETS [OUT.json]
Folder OUT of lodo.py with designs nN.D (N training people, draw D) and cv8 (all people). r per scan and signal, mean of 7, scans averaged inside a person, draws averaged inside a person; people as units."""
import json, re, sys; from pathlib import Path
import numpy as np
from scipy.stats import t as T
out, sets = Path(sys.argv[1]), sys.argv[2].split("+"); Y, SUB = {}, {}
for d in sets:
    for f in sorted((out / "in/maps" / d).glob("*.meta.npz")): z = np.load(f); n = f"{d}:{f.name[:-9]}"; Y[n] = z["Y"].astype(float); SUB[n] = f"{d}:{z['sub']}"
P = sorted(set(SUB.values())); R, N = {}, {}
def corr(a, b): a, b = a - a.mean(0), b - b.mean(0); return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0) + 1e-12)
for c in sorted((out / "pred").glob("*/maps_*")):
    m = re.fullmatch(r"n(\d+)\.(\d+)", c.parent.name)
    if not (m or c.parent.name == "cv8"): continue
    q = {}
    for f in sorted(c.glob("*.npz")):
        z = np.load(f); N.setdefault(int(m[1]) if m else 0, []).append(json.loads(f.with_suffix(".json").read_text())["trained_on"])
        for n in z.files: q.setdefault(SUB[n], []).append(corr(z[n].astype(float), Y[n]).mean())
    if set(q) != set(P): print(c, len(q), "of", len(P), "people, left out"); continue
    R.setdefault((int(m[1]) if m else 0, c.name[5:]), []).append([np.mean(q[p]) for p in P])
ci = lambda v: (v.mean(), T.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))); M = {k: np.mean(v, 0) for k, v in R.items()}; sizes = sorted({k[0] for k in M}, key=lambda x: x or 999); show = lambda v: "%.4f +- %.4f" % ci(v)
print(len(P), "people"); G = np.array([p.split(":")[0] for p in P])
for n in sizes:
    a = {r: M[n, r] for (m, r) in M if m == n}; print(f"{round(np.mean(N[n])):4d} training people ({len(R[n, 'est'])} draws) ", "  ".join(f"{r} {show(v)}" for r, v in a.items()), end="")
    for r in ("mlp", "ridge"):
        if r in a: d = a["est"] - a[r]; print(f"  | linear minus {r} {ci(d)[0]:+.4f} [{ci(d)[0]-ci(d)[1]:+.4f}, {ci(d)[0]+ci(d)[1]:+.4f}] {int((d>0).sum())}/{len(d)}", end="")
    print()
if (32, "est") in M and (0, "est") in M:
    for r in ("est", "mlp"): print(f"growth from 32 people to all, {r}: {ci(M[0, r]-M[32, r])[0]:+.4f} +- {ci(M[0, r]-M[32, r])[1]:.4f}")
print("by set:"); [print(f"  {d:5s}", "  ".join(f"{round(np.mean(N[n]))}: " + " / ".join(f"{M[n, r][G == d].mean():.3f}" for r in ("est", "mlp") if (n, r) in M) for n in sizes)) for d in sets]
if len(sys.argv) > 3: json.dump(dict(people=P, sizes={str(n): float(np.mean(N[n])) for n in sizes}, r={f"{n}/{r}": v.round(5).tolist() for (n, r), v in M.items()}), open(sys.argv[3], "w"))
