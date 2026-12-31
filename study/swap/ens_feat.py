"""Average of the networks that received the aligned features, scored like every model of the paper.
   python ens_feat.py SET OUT.json NAME=FOLDER ...     predictions are standardized within the scan and averaged; r per person is kept"""
import json, os, sys; from pathlib import Path
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model31")]
from cablea import *
set_, out = sys.argv[1:3]; Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of(set_, ["cf2"])}
def load(d):
    P = {}
    for f in sorted(Path(d).glob("*.npz")): z = np.load(f); P.update({k.split("|")[-1]: z[k] for k in z.files if k.split("|")[-1] in Y})
    assert set(P) == set(Y), (d, len(P), len(Y)); return {k: zs(p[-len(Y[k]):].astype(float)) for k, p in P.items()}
def score(P):
    q = {}
    for k, p in P.items(): q.setdefault(k.split("-scan")[0], []).append(corr(p, Y[k]).mean())
    return {u: float(np.mean(v)) for u, v in q.items()}
M = {a.split("=", 1)[0]: load(a.split("=", 1)[1]) for a in sys.argv[3:]}; R = {n: score(P) for n, P in M.items()}; R["ensemble on the features"] = score({k: sum(P[k] for P in M.values()) for k in Y})
print(set_, len(Y), "scans", {n: round(float(np.mean(list(v.values()))), 4) for n, v in R.items()}); json.dump(R, open(out, "w"))
