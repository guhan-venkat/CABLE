"""Scores of H1, H2 and H3.   python score.py h1|h2|h3 PRED OUT.json          (hub)
r per scan and signal from volume 12 on, mean of the seven signals, scans averaged inside a person, people as units; t intervals, two-sided sign flips (100,000 draws), Holm as locked.
h1, h2: targets are Ynb of the UCL cache. h3: the targets of ../lodo/lodo.py, linear estimator from its folder maps_est, the people of all left-out sets together and every set on its own.
PRED holds cable_h1, cable_h2 (cablea.py, "nostate" = without the alertness term), mel, nets, une, nets_h3 (see REPORT.md for the machines that made them)."""
import json, sys; from pathlib import Path
import numpy as np
from scipy.stats import t as T
SIG = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]; SEVEN = [59, 44, 57, 53, 24, 46, 64]       # places of the seven signals among UnEBOLT's 65 outputs
rng = np.random.default_rng(0); test, root, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
def corr(a, b): a, b = a - a.mean(0), b - b.mean(0); return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0) + 1e-12)
def flip(d, n=100000): s = np.concatenate([(rng.choice([-1., 1.], (5000, len(d))) * d).mean(1) for _ in range(n // 5000)]); return float((1 + (np.abs(s) >= abs(d.mean()) - 1e-12).sum()) / (n + 1))
def ci(d): h = T.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return float(d.mean()), float(d.mean() - h), float(d.mean() + h)
def holm(ps):
    o = sorted(ps, key=ps.get); r, top = {}, 0
    for k, n in enumerate(o): top = max(top, min(1, ps[n] * (len(o) - k))); r[n] = top
    return r
def person(n): return n.split("-scan")[0]
def people_r(P, Y):
    d = {}
    for n, y in Y.items(): p = np.asarray(P[n], float); assert p.shape == y.shape and np.isfinite(p).all(), (n, p.shape, y.shape); d.setdefault(person(n), []).append(corr(p, y))
    return np.array([np.mean(d[u], 0) for u in sorted(d)]), sorted(d)
def show(name, d, people=None):
    m, a, b = ci(d); p = flip(d); print(f"  {name:<58s} {m:+.4f} [{a:+.4f}, {b:+.4f}]  p {p:.5f}  ahead in {int((d > 0).sum())}/{len(d)}"); return dict(mean=m, low=a, high=b, p=p, ahead=int((d > 0).sum()), n=len(d))
npz = lambda p: {k: v for k, v in np.load(p).items()}

if test in ("h1", "h2"):
    Y = {f"ucl:sub{f.stem[4:6]}-scan01": np.load(f)["Ynb"][12:].astype(float) for f in sorted(Path("/data/evidence/ucl/cache3").glob("*.npz"))}; assert len(Y) == 16
    c = npz(root / f"cable_{test}/ucl.npz"); M = {"CABLE": {k.split("|")[1]: v for k, v in c.items() if k.startswith("nostate|")}, "CABLE with alertness": {k.split("|")[1]: v for k, v in c.items() if k.startswith("ens|")}}
    for k in ("mlp_train", "mlp_runz", "ridge_train", "ridge_runz"):
        if (root / f"mel/{test}_{k}.npz").exists(): M[f"MEL {'network' if k[:3] == 'mlp' else 'ridge'}, {'scaled by training people' if k.endswith('train') else 'running scaling'}"] = npz(root / f"mel/{test}_{k}.npz")
    for k, name in (("siren", "SIREN"), ("sparcnet", "SPaRCNet")): M[name] = npz(root / f"nets/{k}/new_{test}.npz")
    if test == "h1" and (root / "une/h1.npz").exists(): z = np.load(root / "une/h1.npz"); M["UnEBOLT"] = {f"ucl:{k.split('|')[1]}": z[k][z[k[:-1] + "sel"] >= 12][:, SEVEN] for k in z.files if k.startswith("test|") and k.endswith("|p")}
    R = {}
    for k, P in M.items(): R[k], U = people_r(P, Y)
    mel = max((k for k in R if k.startswith("MEL network")), key=lambda k: R[k].mean()); print(f"{test}: {len(U)} people, trained on {'NeuroBOLT' if test == 'h1' else 'NeuroBOLT + ds003768 rest'}; the better MEL network: {mel}\n\nmodel{'':44s} mean r [95% interval]      above 0   " + "  ".join(SIG))
    for k, r in R.items(): m, a, b = ci(r.mean(1)); print(f"  {k:46s} {m:.4f} [{a:.4f}, {b:.4f}]   {int((r.mean(1) > 0).sum())}/{len(U)}   " + "  ".join(f"{x:{len(s)}.3f}" for x, s in zip(r.mean(0), SIG)))
    print("\nCABLE minus"); X = R["CABLE"].mean(1); D = {k: show(k, X - r.mean(1)) for k, r in R.items() if k != "CABLE"}; order = [k for k in (["SIREN", "SPaRCNet", "UnEBOLT"] if test == "h1" else ["SIREN", "SPaRCNet", mel]) if k in D]; H = holm({k: D[k]["p"] for k in order})
    print(f"primary: CABLE minus {mel}, p {D[mel]['p']:.5f}" if test == "h1" else "", "Holm" if test == "h1" else "Holm (not in the protocol for H2, added)", {k: round(v, 5) for k, v in H.items()})
    print("by signal: CABLE minus"); [print(f"  {k:46s} " + "  ".join(f"{s} {ci(R['CABLE'][:, j] - R[k][:, j])[0]:+.3f}" for j, s in enumerate(SIG))) for k in D]
    names = list(Y); print("\nscrambled control: every prediction against the scan of every other person (mean over the 15 others, people as units)"); C = {}
    for k, P in M.items(): v = np.array([np.mean([corr(np.asarray(P[a], float), Y[b]).mean() for b in names if b != a]) for a in names]); m, a, b = ci(v); C[k] = dict(mean=m, low=a, high=b); print(f"  {k:46s} {m:+.4f} [{a:+.4f}, {b:+.4f}]")
    json.dump(dict(test=test, set="UCL", people=U, signals=SIG, better_mel=mel, r={k: r.round(5).tolist() for k, r in R.items()}, minus={k: d for k, d in D.items()}, holm=H, scrambled=C), open(out, "w"), indent=0)
else:
    run = Path("/data/lodo/run"); SETS = ["nb", "rest", "dg", "ucl", "nat"]; Y = {}
    for d in SETS:
        for f in sorted((run / "in/maps" / d).glob("*.meta.npz")): Y[f"{d}:{f.name[:-9]}"] = np.load(f)["Y"].astype(float)
    M = {"linear (CABLE's estimator)": {}, "SIREN on the maps": {}, "SPaRCNet on the maps": {}}
    for d in SETS:
        for k, f in zip(M, (run / f"pred/lodo/maps_est/{d}.npz", root / f"nets_h3/siren_m01/h3_{d}.npz", root / f"nets_h3/sparcnet_m01/h3_{d}.npz")):
            if f.exists(): M[k].update(npz(f))
    M = {k: P for k, P in M.items() if set(P) == set(Y) or print(f"{k}: {len(P)} of {len(Y)} runs, left out")}; R = {k: people_r(P, Y) for k, P in M.items()}; U = R["linear (CABLE's estimator)"][1]; R = {k: v[0] for k, v in R.items()}; D = np.array([u.split(":")[0] for u in U]); lin = R["linear (CABLE's estimator)"]
    nets = [k for k in ("SIREN on the maps", "SPaRCNet on the maps") if k in R]; print(f"h3: {len(U)} people of left-out sets", {d: int((D == d).sum()) for d in SETS}, "\n\nmodel" + " " * 36 + "mean r   " + "   ".join(f"{d:>5s}" for d in SETS) + "    " + "  ".join(SIG))
    for k, r in R.items(): m = r.mean(1); print(f"  {k:36s} {m.mean():.4f}   " + "   ".join(f"{m[D == d].mean():.3f}" for d in SETS) + "    " + "  ".join(f"{x:{len(s)}.3f}" for x, s in zip(r.mean(0), SIG)))
    res = {}
    if len(nets) == 2:
        both = np.mean([R[k].mean(1) for k in nets], 0); d = lin.mean(1) - both; print("\nlinear minus the mean of SIREN and SPaRCNet (H3)"); res["all sets"] = show("all left-out sets together", d)
        for s in SETS: res[s] = show(f"   {s}", d[D == s])
    print("\nlinear minus each network"); [res.update({k: show(k, lin.mean(1) - R[k].mean(1))}) for k in R if k != "linear (CABLE's estimator)"]
    json.dump(dict(test="h3", people=U, signals=SIG, r={k: r.round(5).tolist() for k, r in R.items()}, tests=res), open(out, "w"), indent=0)
print("SCORED", test, "->", out)
