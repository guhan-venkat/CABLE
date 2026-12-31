"""Part Y: models trained on six regions without the global signal, scored on the same six regions (as score_six.py, for any list of models).
    python score_own6.py SET OUT.json NAME=FOLDER[:PREFIX] ...        PREFIX: ens, nostate ... for the files of cablea.py
Measured: every region after the measured global signal has been regressed out over the scored volumes. r per scan and region, mean of six, scans inside a person, then people."""
import json, os, sys; from pathlib import Path
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model31")]
from versus import *
def less(x): x = zs(np.asarray(x, float)); g = x[:, 6:]; return x[:, :6] - g * (x[:, :6] * g).mean(0)
def load(d, pre):
    P = {}
    for f in sorted(Path(d).glob("*.npz")):
        z = np.load(f); P.update({k.split("|")[-1]: z[k] for k in z.files if not pre or k.startswith(pre + "|")})
    return P
set_, out = sys.argv[1:3]; YF = os.environ.get("YFILE")                                                       # YFILE: the measured signals in one file, written where the data are and read elsewhere
Y = {k: v for k, v in np.load(YF).items()} if YF and Path(YF).exists() else {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of(set_, ["cf2"])}
if YF and not Path(YF).exists(): np.savez(YF, **Y)
T = {x: less(Y[x]) for x in Y}; U = sorted({person(x) for x in Y}); R = {}
for q in sys.argv[3:]:
    n, p = q.split("="); d, _, pre = p.partition(":"); P = load(d, pre)
    if not set(P) >= set(Y): print("left out:", n, len(P), "of", len(Y)); continue
    assert all(P[x].shape[1] == 6 for x in Y), n; R[n] = {u: np.mean([corr(P[x][-len(Y[x]):].astype(float), T[x]) for x in Y if person(x) == u], 0) for u in U}
ci = lambda v: tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); print(set_, len(U), "people", len(Y), "scans")
for n, r in R.items(): v = np.array([r[u].mean() for u in U]); print(f"  {n:28s} {v.mean():.4f} [{v.mean() - ci(v):.4f}, {v.mean() + ci(v):.4f}]")
json.dump(dict(set=set_, r={n: {str(u): np.round(v, 5).tolist() for u, v in r.items()} for n, r in R.items()}), open(out, "w"))
