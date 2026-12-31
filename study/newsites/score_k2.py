"""K2: the models of H1 (a) and H2 (b) on ds000116, a second site that none of them has seen; and both sites together (33 people, site as stratum).
    python score_k2.py a|b ROOT OUT.json          (hub)   ROOT holds cable_k2a, cable_k2b, mel_k2, nets_k2, une/k2.npz and, for the pooled test, ../ of the H1 and H2 files (cable_h1, mel, nets, une)
r per scan and signal from volume 12 on, mean of the seven signals, scans averaged inside a person, people as units; t intervals, two-sided sign flips, Holm over SIREN, SPaRCNet, UnEBOLT as locked.
The networks also predicted UCL again: the largest difference from the stored H1 and H2 predictions is printed (they should be the same models)."""
import json, sys; from pathlib import Path
sys.argv, args = [sys.argv[0]], sys.argv[1:]; import numpy as np
from scipy.stats import t as T
which, root, out = args[0], Path(args[1]), args[2]; h = dict(a="h1", b="h2")[which]; SIG = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]; SEVEN = [59, 44, 57, 53, 24, 46, 64]; rng = np.random.default_rng(0)
def corr(a, b): a, b = a - a.mean(0), b - b.mean(0); return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0) + 1e-12)
def flip(d, n=100000): s = np.concatenate([(rng.choice([-1., 1.], (5000, len(d))) * d).mean(1) for _ in range(n // 5000)]); return float((1 + (np.abs(s) >= abs(d.mean()) - 1e-12).sum()) / (n + 1))
def ci(d): q = T.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return float(d.mean()), float(d.mean() - q), float(d.mean() + q)
def holm(ps):
    o = sorted(ps, key=ps.get); r, top = {}, 0
    for k, n in enumerate(o): top = max(top, min(1, ps[n] * (len(o) - k))); r[n] = top
    return r
npz = lambda p: {k: v for k, v in np.load(p).items()}; person = lambda n: n.split("-scan")[0]
def people(P, Y):
    d = {}
    for n, y in Y.items(): p = np.asarray(P[n], float); assert p.shape == y.shape and np.isfinite(p).all(), (n, p.shape, y.shape); d.setdefault(person(n), []).append(corr(p, y))
    return np.array([np.mean(d[u], 0) for u in sorted(d)]), sorted(d)
FM = Path("/data/ev116/bridge009/ds000116_fcz/cache3"); runs = json.load(open("/data/folds2/c4_folds.json"))["runs"]; Yo = {f"odd:{n}": np.load(FM / f"{n}.npz")["Ynb"][12:].astype(float) for n in runs}
Yu = {f"ucl:sub{f.stem[4:6]}-scan01": np.load(f)["Ynb"][12:].astype(float) for f in sorted(Path("/data/evidence/ucl/cache3").glob("*.npz"))}; assert len(Yo) == 102 and len(Yu) == 16
def cable(folder, key, tag): z = np.load(folder); return {f"{tag}:{k.split('|')[1].split(':')[-1]}": z[k] for k in z.files if k.startswith(key + "|")}
def une(z): return {f"ucl:{k.split('|')[1]}": z[k][z[k[:-1] + "sel"] >= 12][:, SEVEN] for k in z.files if k.startswith("test|") and k.endswith("|p")}
C = root / f"cable_k2{which}/odd.npz"; M = {"CABLE": cable(C, "nostate", "odd"), "CABLE with alertness": cable(C, "ens", "odd")}; H = {"CABLE": cable(root / f"cable_{h}/ucl.npz", "nostate", "ucl")}
for k in ("mlp_train", "mlp_runz", "ridge_train", "ridge_runz"):
    name = f"MEL {'network' if k[:3] == 'mlp' else 'ridge'}, {'scaled by training people' if k.endswith('train') else 'running scaling'}"; M[name] = npz(root / f"mel_k2/{h}_{k}.npz"); H[name] = npz(root / f"mel/{h}_{k}.npz")
for k, name in (("siren", "SIREN"), ("sparcnet", "SPaRCNet")):
    f = root / f"nets_k2/{k}/new_k2{which}.npz"
    if f.exists(): M[name] = npz(f); H[name] = npz(root / f"nets/{k}/new_{h}.npz")
if which == "a" and (root / "une/k2.npz").exists(): M["UnEBOLT"] = npz(root / "une/k2.npz"); H["UnEBOLT"] = une(np.load(root / "une/h1.npz"))
print("same models as in", h, "- largest difference on UCL, in SD of the prediction:", {k: round(max(float(np.abs(np.asarray(P[n], float) - np.asarray(H[k][n], float)).max() / np.std(H[k][n])) for n in H[k]), 5) for k, P in M.items() if k in H and any(n.startswith("ucl:") for n in P)})
R, S, W = {}, {}, {}
for k, P in M.items(): R[k], U = people(P, Yo)
for k, P in H.items(): S[k], V = people(P, Yu)
mel = max((k for k in R if k.startswith("MEL network")), key=lambda k: R[k].mean()); print(f"\nds000116: {len(U)} people, {len(Yo)} runs, trained on {'NeuroBOLT' if which == 'a' else 'NeuroBOLT + ds003768 rest'}; the better MEL network: {mel}\n\nmodel{'':40s} mean r [95% interval]     above 0   " + "  ".join(SIG))
for k, r in R.items(): m, a, b = ci(r.mean(1)); print(f"  {k:42s} {m:.4f} [{a:.4f}, {b:.4f}]   {int((r.mean(1) > 0).sum())}/{len(U)}   " + "  ".join(f"{x:{len(s)}.3f}" for x, s in zip(r.mean(0), SIG)))
def show(k, d): m, a, b = ci(d); p = flip(d); print(f"  {k:42s} {m:+.4f} [{a:+.4f}, {b:+.4f}]  p {p:.5f}  ahead in {int((d > 0).sum())}/{len(d)}"); return dict(mean=m, low=a, high=b, p=p, ahead=int((d > 0).sum()), n=len(d))
print("\nCABLE minus, ds000116"); X = R["CABLE"].mean(1); D = {k: show(k, X - r.mean(1)) for k, r in R.items() if k != "CABLE"}; three = [k for k in ("SIREN", "SPaRCNet", "UnEBOLT") if k in D]; Q = holm({k: D[k]["p"] for k in three}); print("primary: CABLE minus", mel, "p", round(D[mel]["p"], 5), "| Holm", {k: round(v, 5) for k, v in Q.items()})
print("\nCABLE minus, both new sites, every person once; the mean of the two sites and all 33 people"); B = {}
for k in S:
    if k == "CABLE": continue
    d = np.r_[X - R[k].mean(1), S["CABLE"].mean(1) - S[k].mean(1)]; B[k] = show(k, d); B[k]["site_mean"] = float((d[:len(U)].mean() + d[len(U):].mean()) / 2)
json.dump(dict(test="k2" + which, set="ds000116", people=U, signals=SIG, better_mel=mel, r={k: r.round(5).tolist() for k, r in R.items()}, minus=D, holm=Q, both_sites=B, ucl=dict(people=V, r={k: r.round(5).tolist() for k, r in S.items()})), open(out, "w"), indent=0); print("SCORED", out)
