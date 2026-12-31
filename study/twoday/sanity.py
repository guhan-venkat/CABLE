"""Checks 1 and 4 of the protocol and one of the bookkeeping.   python sanity.py CAL POP ROT MEMBER OUT.json
1 the population arm of nat_model.py cal is the prediction that cablea.combine saved   2 one member trained on fMRI turned by half a run against the EEG (ROTATE=1), scored on the true and on the turned targets; the same member trained on the true ones"""
import json, sys
from pathlib import Path
import numpy as np, score_twoday as S, runs as N
cal, pop, rot, m, out = sys.argv[1:]; U, P, Y = S.load(cal); o = {}
Z = {n: z[f"ens|{n}"] for f in sorted(Path(pop).glob("nat?.npz")) for z in [np.load(f)] for n in U["runs"] if f"ens|{n}" in z.files}
o["population arm against cablea.combine: largest difference in SD of the prediction"] = float(max(np.abs(P["pop"][n] - Z[n]).max() / Z[n].std() for n in Z)); o["runs compared"] = len(Z)
turn = lambda y: np.roll(y, len(y) // 2, axis=0)
def level(folder, target):
    v = {}
    for f in sorted(Path(folder).glob("nat?.npz")):
        z = np.load(f)
        for n in U["runs"]:
            if f"{m}|{n}" in z.files and N.person(n) in U["days"]: v.setdefault(N.person(n), []).append(S.corr(z[f"{m}|{n}"].astype(float), target(Y[n])).mean())
    x = [np.mean(v[q]) for q in sorted(v)]; return dict(people=len(x), r=S.ci(x), p=round(S.flip(x), 5), above_zero=int(np.sum(np.array(x) > 0)))
o[f"{m} trained on true fMRI, scored on true fMRI"] = level(pop, lambda y: y)
if Path(rot).exists(): o[f"{m} trained on turned fMRI, scored on true fMRI"] = level(rot, lambda y: y); o[f"{m} trained on turned fMRI, scored on turned fMRI"] = level(rot, turn); o["picked on turned fMRI"] = {f.stem: json.loads(str(np.load(f)["picked"])) for f in sorted(Path(rot).glob("nat?.npz"))}
o[f"{m} trained on true fMRI, scored on turned fMRI"] = level(pop, turn); o["picked"] = {f.stem: [json.loads(str(np.load(f)["picked"])), round(float(np.load(f)["inner"].max()), 4)] for f in sorted(Path(pop).glob("nat?.npz"))}
json.dump(o, open(out, "w"), indent=1); print(json.dumps(o, indent=1))
