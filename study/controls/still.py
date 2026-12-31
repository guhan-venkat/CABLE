"""r in volumes without head movement: framewise displacement below 0.2 mm in the volume and in the three volumes before it (the rule of Part C and of ../model/beyond.py), for several models.
    python still.py SET OUT.json NAME=KIND:PATH ...        kinds and environment as in takeout.py; not for the NeuroBOLT data, which come without displacement
Scans with fewer than 60 such volumes are left out of both scores. r per scan and signal, seven signals, scans inside a person, people."""
import os, sys; from pathlib import Path
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model31"), os.path.dirname(os.path.abspath(__file__))]
import json, numpy as np
from takeout import get, runs_of, FIRST, FMRI, NAT, person, corr, tdist
def displacement(r):
    s, n = r["set"], r["run"].split(":")[-1]; s, n = ("nat", NAT[n]) if NAT else (s, n); q = n.split("-scan")
    f = Path(os.environ.get("UCLFMRI", "/data/evidence/ucl/fmri")) / f"sub-{q[0][3:]}_run-{int(q[1])}.npz" if s == "ucl" else FMRI / dict(rest="rest", odd="oddball", nat="fmri")[s] / (f"sub-{q[0][3:]}-run{int(q[1])}.npz" if s == "rest" else f"{q[0]}-scan{int(q[1]):02d}.npz" if s == "odd" else f"{n}.npz")
    return np.load(f, allow_pickle=True)["fd"].astype(float)
if __name__ == "__main__":
    set_, out = sys.argv[1:3]; runs = {r["run"]: r for r in runs_of(set_, ["cf2"])}; Y = {n: r["Ynb"][FIRST:].astype(float) for n, r in runs.items()}; keep, part = {}, []
    for n, r in runs.items(): fd = displacement(r); fd = np.r_[fd, np.repeat(fd[-1], max(0, len(r["Ynb"]) - len(fd)))]; L = np.stack([np.r_[np.zeros(k), fd[:len(fd) - k]] for k in range(4)], 1)[FIRST:FIRST + len(Y[n])]; q = L.max(1) < .2; part.append(q.mean()); keep |= {n: q} if q.sum() >= 60 else {}
    D = dict(set=set_, share_still=float(np.mean(part)), scans=len(keep), of=len(runs), r={}); mean = lambda R: {u: round(float(np.mean([np.mean(v) for n, v in R.items() if person(n) == u])), 6) for u in sorted({person(n) for n in R})}
    for a in sys.argv[3:]:
        m, kind = a.split("=", 1); P = {}
        for (_, n), p in get(kind, Y).items(): P.setdefault(n, []).append(np.asarray(p, float))
        D["r"][m] = {t: mean({n: [corr(p[-len(Y[n]):][q], Y[n][q]).mean() for p in P[n]] for n, k in keep.items() for q in [k if t == "still" else np.ones(len(k), bool)]}) for t in ("still", "all")}
        x, y = (np.array(list(D["r"][m][t].values())) for t in ("still", "all")); print(f"{set_} {m:8s} still {x.mean():.4f} all {y.mean():.4f} ({x.mean() / y.mean():.0%}), {len(x)} people, {len(keep)}/{len(runs)} scans, {np.mean(part):.0%} of the volumes still", flush=True)
    json.dump(D, open(out, "w"), indent=0)
