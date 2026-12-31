"""Part Z: whitening with another recording of the same person. r per scan and signal over the whole scan, the volumes of the first three minutes and those after the fifth, mean of 7 signals, scans inside a person.
    python score_other.py SET OUT.json NAME=FOLDER[:PREFIX] ...       only people with two or more recordings in the set; PREFIX nostate (default) or ens
    python score_other.py pool FILE.json ...                          the comparisons of Part Z, by set and over all people"""
import json, os, sys; from pathlib import Path
import numpy as np
from scipy.stats import t as tdist
WIN = dict(whole=(0, 1e9), first3=(0, 180), after5=(300, 1e9)); PAIRS = [("othw", "popw"), ("own", "othw"), ("selfw", "own"), ("selfw", "popw"), ("own", "popw"), ("dayw", "popw"), ("othw", "dayw"), ("othfix", "own"), ("othfix", "othw"), ("popw", "strw"), ("othw", "strw"), ("strw", "level"), ("own", "strw"), ("popw", "level"), ("own", "siren"), ("othfix", "siren")]
def line(d): d = np.asarray(d, float); d = d[np.isfinite(d)]; h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+.4f} [{d.mean() - h:+.4f}, {d.mean() + h:+.4f}] {int((d > 0).sum())}/{len(d)}"
def tests(P, w):
    names = sorted({a for p in P.values() for a in p}); print(f"  {w:7s}", " ".join(f"{a} {np.nanmean([p[a][w] for p in P.values() if a in p]):.4f}" for a in names))
    for a, b in PAIRS:
        d = [p[a][w] - p[b][w] for p in P.values() if a in p and b in p]
        if len(d) > 2: print(f"          {a:6s} - {b:6s} {line(d)}")
if sys.argv[1] == "pool":
    A = {}
    for f in sys.argv[2:]:
        x = json.load(open(f)); print(x["set"], len(x["people"]), "people"); [tests(x["people"], w) for w in WIN]; A.update({x["set"] + ":" + k: v for k, v in x["people"].items()})
    if len(sys.argv) > 3: print("ALL", len(A), "people"); [tests(A, w) for w in WIN]
    raise SystemExit
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model31")]
from versus import *
set_, out = sys.argv[1:3]; RUN = {r["run"]: (r["Ynb"][FIRST:].astype(float), float(r["tr"]), r["sub"]) for r in runs_of(set_, ["cf2"])}; cnt = {}
for _, _, u in RUN.values(): cnt[u] = cnt.get(u, 0) + 1
P = {str(u): {} for u, c in cnt.items() if c > 1}
for q in sys.argv[3:]:
    n, p = q.split("="); d, _, pre = p.partition(":"); pre = pre or "nostate"; Z = {}
    for f in sorted(Path(d).glob("*.npz")): z = np.load(f); Z.update({k.split("|")[-1]: z[k] for k in z.files if k.startswith(pre + "|")} if pre != "net" else {k.split("|")[-1]: z[k] for k in z.files})
    if not set(Z) >= set(RUN): print("left out:", n, len(Z), "of", len(RUN)); continue
    S = {}
    for x, (y, tr, u) in RUN.items():
        if str(u) not in P: continue
        t = (np.arange(len(y)) + FIRST) * tr; o = Z[x][-len(y):].astype(float); S.setdefault(str(u), []).append({w: float(np.mean(corr(o[m], y[m]))) if (m := (t >= a) & (t < b)).sum() >= 30 else np.nan for w, (a, b) in WIN.items()})
    for u, v in S.items(): P[u][n] = {w: float(np.nanmean([k[w] for k in v])) if np.isfinite([k[w] for k in v]).any() else float("nan") for w in WIN}
json.dump(dict(set=set_, people=P), open(out, "w")); print(set_, len(P), "people with two or more recordings,", sum(c for c in cnt.values() if c > 1), "scans"); [tests(P, w) for w in WIN]
