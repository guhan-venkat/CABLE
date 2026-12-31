"""Part F of the protocol: whole data sets left out.   python score_lodo.py OUT SETS [ONLY]     OUT = folder of lodo.py, SETS joined by +
r per scan and signal, mean of 7, scans averaged inside a person, people as units; t intervals, two-sided sign flips (100,000 draws), Holm over F1 and F3. Env SAVE=file.json keeps r per person."""
import json, os, sys; from pathlib import Path
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model14"), os.environ.get("SWAP", "/data/code/swap")]
from cablea import *
from scipy.stats import t as tdist
rng = np.random.default_rng(0); out, sets = Path(sys.argv[1]), sys.argv[2].split("+")
def flip(d, n=100000): d = np.asarray(d, float); s = np.concatenate([(rng.choice([-1., 1.], (5000, len(d))) * d).mean(1) for _ in range(n // 5000)]); return (1 + (np.abs(s) >= abs(d.mean()) - 1e-12).sum()) / (n + 1)
def ci(d): d = np.asarray(d, float); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return d.mean(), d.mean() - h, d.mean() + h
def show(name, d, by=None):
    m, a, b = ci(d); p = flip(d); s = ""
    if by is not None: s = "  | " + "  ".join(f"{k} {np.mean([x for x, q in zip(d, by) if q == k]):+.3f}" for k in sets)
    print(f"  {name:<66s} {m:+.4f} [{a:+.4f}, {b:+.4f}]  p {p:.5f}  {int((np.asarray(d) > 0).sum())}/{len(d)}{s}"); return p
Y, SUB = {}, {}
for d in sets:
    for f in sorted((out / "in/maps" / d).glob("*.meta.npz")): z = np.load(f); n = f"{d}:{f.name[:-9]}"; Y[n] = z["Y"].astype(float); SUB[n] = f"{d}:{z['sub']}"
P = sorted(set(SUB.values())); D = [p.split(":")[0] for p in P]; R = {}
for dsg in ("lodo", "cv8"):
    for c in sorted((out / "pred" / dsg).glob("*_*")) if (out / "pred" / dsg).exists() else []:
        q = {}
        for f in sorted(c.glob("*.npz")):
            z = np.load(f)
            for n in z.files:
                if n in Y: q.setdefault(SUB[n], []).append(corr(z[n].astype(float), Y[n]).mean())
        if set(q) == set(P): R[dsg, c.name] = np.array([np.mean(q[p]) for p in P])
        else: print(f"{dsg} {c.name}: {len(q)} of {len(P)} people, left out")
print(len(P), "people", {d: D.count(d) for d in sets}); print("\nmean r over people" + " " * 12 + "all    " + "  ".join(f"{d:>5s}" for d in sets) + "   mean of the sets")
for (dsg, c), r in R.items(): m = [r[[x == d for x in D]].mean() for d in sets]; print(f"  {dsg:4s} {c:<14s} {r.mean():.4f}   " + "  ".join(f"{x:.3f}" for x in m) + f"   {np.mean(m):.4f}")
for inp in ("maps", "fine"):
    if ("lodo", f"{inp}_est") not in R: continue
    nets = [k for k in (f"{inp}_mlp", f"{inp}_mlps") if ("lodo", k) in R]; best = max(nets, key=lambda k: R["lodo", k].mean()); print(f"\n== {inp}; the better network in left-out sets: {best}")
    d1 = R["lodo", f"{inp}_est"] - R["lodo", best]; p1 = show("F1 new sets: linear minus network", d1, D)
    if ("cv8", best) in R: d2 = R["cv8", f"{inp}_est"] - R["cv8", best]; show("F2 familiar sets: linear minus network", d2, D); p3 = show("F3 = F1 - F2", d1 - d2, D); a = sorted([("F1", p1), ("F3", p3)], key=lambda x: x[1]); print("     Holm:", {a[0][0]: min(1, 2 * a[0][1]), a[1][0]: max(min(1, 2 * a[0][1]), a[1][1])})
    for k in ("mlp", "mlps", "sgd", "ridge"):
        for dsg in ("lodo", "cv8"):
            if (dsg, f"{inp}_{k}") in R: show(f"   {dsg}: linear minus {k}", R[dsg, f"{inp}_est"] - R[dsg, f"{inp}_{k}"], D)
    if ("lodo", f"{inp}_sgd") in R: show("   new sets: gradient-trained linear minus network", R["lodo", f"{inp}_sgd"] - R["lodo", best], D)
if all(("lodo", f"{i}_est") in R for i in ("maps", "fine")):
    print("\n== F4 alignment, linear estimator"); show("new sets: aligned minus unaligned", R["lodo", "maps_est"] - R["lodo", "fine_est"], D)
    if ("cv8", "maps_est") in R and ("cv8", "fine_est") in R: show("familiar sets: aligned minus unaligned", R["cv8", "maps_est"] - R["cv8", "fine_est"], D)
print("\n== from familiar to new sets"); [show(f"{c}", R["cv8", c] - R["lodo", c], D) for (dsg, c) in R if dsg == "lodo" and ("cv8", c) in R]
if os.environ.get("SAVE"): json.dump(dict(people=P, r={f"{a}/{b}": v.round(5).tolist() for (a, b), v in R.items()}), open(os.environ["SAVE"], "w"))
