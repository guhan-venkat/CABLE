"""A3 of ADDENDUM_outside.md, scores. Exploratory.   python explore_score.py XDIR FITDIR OUT.json
For every changed version of the EEG features (explore.py): r with the real fMRI of another day (cuneus; mean of the four regions that the flicker drives), and the size of the predicted response to the flicker in SD of the plain prediction."""
import json, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import scoring as S
FOUR = ["Occipital pole", "Inferior occipital gyrus", "Calcarine cortex posterior", "Descending occipital gyrus"]; F = sorted(Path(sys.argv[1]).glob("x_m*.npz")); assert len(F) == 12, len(F); Z = [np.load(f) for f in F]; keys = Z[0].files; X = {k: np.mean([z[k] for z in Z], 0) for k in keys}
T, names = {}, None
for n in S.CHK: T[n], names = S.truth(n)
ix = [names.index(n) for n in FOUR]; cu = S.seven(names)[0]; o = {}; V = list(dict.fromkeys(k.split("|")[1] for k in keys)); f = lambda q: f"{q['mean']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] p {q['p']:.4f} above {q['above']}/{q['n']}"
P0 = {str(r): z["P"][i] for z in (np.load(g) for g in sorted(Path(sys.argv[2]).glob("N_f?.npz"))) for i, r in enumerate(z["test"])}; o["check: largest difference from the fitted model, plain"] = float(max(np.abs(X[k] - P0[k.split("|")[0]]).max() for k in keys if k.endswith("|plain")))
B = {}
for v in V:
    for k in ("out", "off", "on"):
        Q = [(r, n) for r in sorted({q.split("|")[0] for q in keys if q.endswith("|" + v)}) if S.kind(r) == k for n in S.truth_of(r)]
        if not Q: continue
        c = S.by_person({(r, n): np.r_[S.corr(X[f"{r}|{v}"], T[n])[cu], S.corr(X[f"{r}|{v}"][:, ix], T[n][:, ix]).mean()] for r, n in Q}); sd = {r: X[f"{r}|plain"].std(0) for r, _ in Q}
        z = S.by_person({(r, n): (lambda y: (y - y.mean(0)) * S.stim(S.person(r))[:, None])(X[f"{r}|{v}"]).mean(0) / sd[r] for r, n in Q}); B[v, k] = c
        o[f"{v} | {k}"] = {"r cuneus": S.group([x[0] for x in c.values()]), "r four regions": S.group([x[1] for x in c.values()]), "predicted size, cuneus": S.group([x[cu] for x in z.values()]), "predicted size, occipital pole": S.group([x[ix[0]] for x in z.values()])}
        if v != "plain": o[f"{v} | {k}"].update({"r cuneus, minus plain": S.group([c[p][0] - B["plain", k][p][0] for p in c]), "r four regions, minus plain": S.group([c[p][1] - B["plain", k][p][1] for p in c])})
json.dump(o, open(sys.argv[3], "w"), indent=1)
for n, q in o.items(): print(n, q if not isinstance(q, dict) else ""); [print("     ", m.ljust(32), f(x)) for m, x in q.items()] if isinstance(q, dict) else None
