"""Functional connectivity in new people: the mean connectivity of the training participants (no EEG) beside the predictions of CABLE and UnEBOLT (Part X of PROTOCOL.md).
    TARGETS=65 python connect_sets.py SET CABLE_DIR UNEBOLT_DIR OUT.json
r between the 1,485 pairwise correlations of 55 cortical regions (the list of BOLDFlow; MIT, notice in THIRD_PARTY.md) in the predicted and in the measured scan, volumes 12 on; scans averaged inside a person. SET nb_held: the split released with UnEBOLT (six test scans; OUT also has the mean over scans). ALL64=1: all 64 regions, 2,016 pairs."""
import json, os, sys; from pathlib import Path
import numpy as np; from scipy.stats import t as T
sys.path.insert(0, os.environ.get("MODEL", "/data/code/model31")); os.environ["TARGETS"] = "65"
from cablea import FIRST, runs_of, splits_of
set_, cable, une, dest = sys.argv[1:5]; KEEP = np.arange(64) if os.environ.get("ALL64") else np.setdiff1d(np.arange(64), (1, 8, 10, 14, 20, 21, 24, 46, 63)); U = np.triu_indices(len(KEEP), 1)
r = lambda a, b: float(np.corrcoef(a, b)[0, 1]); vec = lambda x: np.corrcoef(x[:, KEEP], rowvar=False)[U]
def left(a, t): X = np.c_[np.ones(len(t)), t]; return a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
RUNS = runs_of(set_, ["cf2"]); names = [q["run"] for q in RUNS]; runs = {q["run"]: q for q in RUNS}; sub = {n: q["sub"] for n, q in runs.items()}; Y = {n: np.asarray(q["Ynb"], float)[FIRST:, :64] for n, q in runs.items()}; F = {n: vec(y) for n, y in Y.items()}; P = {"CABLE": {}, "UnEBOLT": {}}
for m, d, a, b in (("CABLE", cable, "ens|", ""), ("UnEBOLT", une, "test|", "|p")):
    for f in sorted(Path(d).glob("*.npz")): z = np.load(f); P[m].update({k.split("|")[1]: z[k] for k in z.files if k.startswith(a) and k.endswith(b)})
    if set_ != "nb_held": assert set(P[m]) >= set(runs), (m, len(P[m]), len(runs))
R = {}
def put(m, n, v): R.setdefault(m, {}).setdefault(str(sub[n]), []).append(v)
seen = set()
for tr, te in splits_of(set_, RUNS, "to").values():
    train, test = [names[i] for i in tr], [names[i] for i in te]
    assert test and not {sub[n] for n in test} & {sub[n] for n in train}; tem = np.tanh(np.mean([np.arctanh(F[n]) for n in train], 0))
    for n in test:
        assert n not in seen; seen.add(n); put("template", n, r(tem, F[n]))
        for m in P: f = vec(np.asarray(P[m][n], float)[-len(Y[n]):, :64]); put(m, n, r(f, F[n])); put(m + " beyond template", n, r(left(f, tem), left(F[n], tem)))
assert seen == set(runs) or set_ == "nb_held", (len(seen), len(runs))
def ci(v): v = np.asarray(v); h = T.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return f"{v.mean():.4f} [{v.mean() - h:.4f}, {v.mean() + h:.4f}] {int((v > 0).sum())}/{len(v)}"
print("mean over the test scans:", {m: round(float(np.mean([x for v in q.values() for x in v])), 4) for m, q in R.items()}); people = sorted(R["template"]); V = {m: np.array([np.mean(q[u]) for u in people]) for m, q in R.items()}; print(set_, len(people), "people", len(runs), "scans"); [print(f"  {m:26s} {ci(v)}") for m, v in V.items()]; [print(f"  template minus {m}: {ci(V['template'] - V[m])}") for m in P]; print("  CABLE minus UnEBOLT:", ci(V["CABLE"] - V["UnEBOLT"]))
json.dump(dict(set=set_, people=people, r={m: v.round(5).tolist() for m, v in V.items()}), open(dest, "w"))
