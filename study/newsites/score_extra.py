"""Two further rows for the table of the new sites: the single linear model (first of CABLE's twelve, g = 0) and the average of the four networks.
    python score_extra.py ROOT OUT.json        ROOT as for score_k2.py, with one_h1, one_h2, one_k2a, one_k2b (cablea.py, member m01, `to`)"""
import json, sys; from pathlib import Path
import numpy as np
from scipy.stats import t as T
root, out = Path(sys.argv[1]), sys.argv[2]; SEVEN = [59, 44, 57, 53, 24, 46, 64]; rng = np.random.default_rng(0)
def corr(a, b): a, b = a - a.mean(0), b - b.mean(0); return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0) + 1e-12)
def flip(d, n=100000): s = np.concatenate([(rng.choice([-1., 1.], (5000, len(d))) * d).mean(1) for _ in range(n // 5000)]); return float((1 + (np.abs(s) >= abs(d.mean()) - 1e-12).sum()) / (n + 1))
def show(k, d): q = T.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); p = flip(d); print(f"  {k:52s} {d.mean():+.4f} [{d.mean() - q:+.4f}, {d.mean() + q:+.4f}] p {p:.5f} {int((d > 0).sum())}/{len(d)}"); return dict(mean=float(d.mean()), low=float(d.mean() - q), high=float(d.mean() + q), p=p, ahead=int((d > 0).sum()), n=len(d))
npz = lambda p: {k: v for k, v in np.load(p).items()}; person = lambda n: n.split("-scan")[0]; z = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-9)
def people(P, Y):
    d = {}
    for n, y in Y.items(): p = np.asarray(P[n], float); assert p.shape == y.shape and np.isfinite(p).all(), n; d.setdefault(person(n), []).append(corr(p, y).mean())
    return np.array([np.mean(d[u]) for u in sorted(d)]), sorted(d)
FM = Path("/data/ev116/bridge009/ds000116_fcz/cache3"); runs = json.load(open("/data/folds2/c4_folds.json"))["runs"]
Y = {"odd": {f"odd:{n}": np.load(FM / f"{n}.npz")["Ynb"][12:].astype(float) for n in runs}, "ucl": {f"ucl:sub{f.stem[4:6]}-scan01": np.load(f)["Ynb"][12:].astype(float) for f in sorted(Path("/data/evidence/ucl/cache3").glob("*.npz"))}}
def cable(f, key, tag): q = np.load(f); return {f"{tag}:{k.split('|')[1].split(':')[-1]}": q[k] for k in q.files if k.startswith(key + "|")}
def une(q): return {f"ucl:{k.split('|')[1]}": q[k][q[k[:-1] + "sel"] >= 12][:, SEVEN] for k in q.files if k.startswith("test|") and k.endswith("|p")}
J = {}
for test, tag, c, one, mel, net, u in (("h1", "ucl", "cable_h1/ucl.npz", "one_h1/ucl.npz", "mel/h1_mlp_runz.npz", "nets/{}/new_h1.npz", "une/h1.npz"), ("k2a", "odd", "cable_k2a/odd.npz", "one_k2a/odd.npz", "mel_k2/h1_mlp_runz.npz", "nets_k2/{}/new_k2a.npz", "une/k2.npz"),
                                       ("h2", "ucl", "cable_h2/ucl.npz", "one_h2/ucl.npz", "mel/h2_mlp_runz.npz", "nets/{}/new_h2.npz", None), ("k2b", "odd", "cable_k2b/odd.npz", "one_k2b/odd.npz", "mel_k2/h2_mlp_runz.npz", "nets_k2/{}/new_k2b.npz", None)):
    M = {"CABLE": cable(root / c, "nostate", tag), "MEL network": npz(root / mel), "SIREN": npz(root / net.format("siren")), "SPaRCNet": npz(root / net.format("sparcnet"))}
    if u: M["UnEBOLT"] = une(np.load(root / u)) if tag == "ucl" else npz(root / u)
    M = {k: {n: P[n] for n in Y[tag]} for k, P in M.items()}; nets = [k for k in M if k != "CABLE"]; M["Average of the networks"] = {n: sum(z(np.asarray(M[k][n], float)) for k in nets) for n in Y[tag]}
    if (root / one).exists(): M["Single linear model"] = cable(root / one, "nostate", tag)
    R = {}
    for k, P in M.items(): R[k], U = people(P, Y[tag])
    print(test, len(U), "people", {k: round(float(r.mean()), 4) for k, r in R.items()}); D = {k: show("CABLE minus " + k, R["CABLE"] - r) for k, r in R.items() if k != "CABLE"}; O = {}
    if "Single linear model" in R: O = {k: show("single linear model minus " + k, R["Single linear model"] - r) for k, r in R.items() if k != "Single linear model"}
    J[test] = dict(people=U, r={k: r.round(5).tolist() for k, r in R.items()}, cable_minus=D, single_minus=O)
json.dump(J, open(out, "w"), indent=0); print("SCORED", out)
