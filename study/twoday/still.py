"""Exploratory, after the result: the main differences on still volumes only.   python still.py CAL OUT.json
Definition of ../model/beyond.py: a volume is still if the displacement of it and of the three volumes before it is below .2 mm; runs with at least 60 still volumes. r is taken over the still volumes; beside it r over all volumes of the same runs."""
import json, sys
import numpy as np, score_twoday as S, runs as N
U, P, Y = S.load(sys.argv[1]); arms = ("pop", "day", "same", "daym", "sham"); q, share = {}, {}
for n in P["day"]:
    fd = np.load(f"/data/nat/fmri/{n}.npz")["fd"].astype(float); L = np.stack([np.r_[np.zeros(k), fd[:len(fd) - k]] for k in range(4)], 1)[S.FIRST:S.FIRST + len(Y[n])]; m = L.max(1) < .2; share[n] = m.mean()
    if m.sum() >= 60: q[n] = m
U2 = dict(U, runs=[n for n in U["runs"] if n in q]); keep = {p: d for p, d in U["days"].items() if all(any(N.person(n) == p and N.session(n) == s for n in q) for s in d)}; U2["days"] = keep
A, B = S.Table(U2, {a: {n: P[a][n][q[n]] for n in q} for a in arms}, {n: Y[n][q[n]] for n in q}), S.Table(U2, {a: {n: P[a][n] for n in q} for a in arms}, {n: Y[n] for n in q}); o = dict(runs=len(q), of=len(P["day"]), share_still=float(np.mean(list(share.values()))), people=len(keep))
print(o)
for name, T in (("still volumes", A), ("all volumes of the same runs", B)):
    for tag, d in (("day 2", 1), ("day 1", 0), ("both directions", None)):
        for x, y in (("day", "pop"), ("day", "sham"), ("same", "pop"), ("daym", "pop")): v = T.compare(x, y, d); o.setdefault(name, {}).setdefault(tag, {})[f"{x} - {y}"] = v; print(f"{name:30s} {tag:16s} {x} - {y:5s} people {v['people']}  {v['a']:.4f} vs {v['b']:.4f}  {v['diff']}  p {v['p']:.5f}  better {v['better']}")
json.dump(o, open(sys.argv[2], "w"), indent=1)
