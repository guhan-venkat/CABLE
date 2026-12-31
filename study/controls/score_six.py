"""V7: models trained on six regions without the global signal, scored on the same six regions, beside the same models trained on the seven signals as measured.
    python score_six.py SET OUT.json SIX_GRID SIX_NETS SEVEN_GRID SEVEN_NETS
SIX_GRID/{maps_est,maps_mlp}, SIX_NETS/{siren_m01,sparcnet_m01}: six columns. SEVEN_*: the same names with seven columns; from these the predicted global signal is regressed out of the predicted regions (noglobal.py).
Measured: every region after the measured global signal has been regressed out over the scored volumes. r per scan and region, mean of six, scans inside a person, then people."""
import json, os, sys; from pathlib import Path
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model30")]
from versus import *
def less(x): x = zs(np.asarray(x, float)); g = x[:, 6:]; return x[:, :6] - g * (x[:, :6] * g).mean(0)
def load(d):
    P = {}
    for f in sorted(Path(d).glob("*.npz")):
        z = np.load(f); P.update({k.split("|")[-1]: z[k] for k in z.files})
    return P
set_, out, a, b, c, d = sys.argv[1:7]; Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of(set_, ["cf2"])}; M = {}
for tag, g, n in (("six", a, b), ("seven", c, d)):
    for k, p in (("linear", f"{g}/maps_est"), ("one hidden layer", f"{g}/maps_mlp"), ("siren", f"{n}/siren_m01"), ("sparcnet", f"{n}/sparcnet_m01")):
        P = load(p)
        if set(P) >= set(Y): M[f"{k}, {tag}"] = {x: (P[x][-len(Y[x]):, :6].astype(float) if tag == "six" else less(P[x][-len(Y[x]):])) for x in Y}
        else: print("left out:", k, tag, len(P), "of", len(Y))
T = {x: less(Y[x]) for x in Y}; U = sorted({person(x) for x in Y}); R = {k: {u: np.mean([corr(m[x], T[x])[:6] for x in Y if person(x) == u], 0) for u in U} for k, m in M.items()}
ci = lambda v: tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); print(set_, len(U), "people")
A = {k: np.array([r[u].mean() for u in U]) for k, r in R.items()}
for k, v in A.items(): print(f"  {k:26s} {v.mean():.4f} [{v.mean() - ci(v):.4f}, {v.mean() + ci(v):.4f}]")
for tag in ("six", "seven"):
    for k in ("one hidden layer", "siren", "sparcnet"):
        if f"{k}, {tag}" in A: q = A[f"linear, {tag}"] - A[f"{k}, {tag}"]; print(f"  linear minus {k}, {tag}: {q.mean():+.4f} [{q.mean() - ci(q):+.4f}, {q.mean() + ci(q):+.4f}] {(q > 0).sum()}/{len(q)}")
json.dump(dict(set=set_, r={k: {str(u): np.round(v, 5).tolist() for u, v in r.items()} for k, r in R.items()}), open(out, "w"))
