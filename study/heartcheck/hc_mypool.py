"""The pooled test on my own rebuilt predictions (all 43 people), from the comparison files written on both machines.      python hc_mypool.py OUT.json compare_nb5.json compare_ucl.json compare_nat.json"""
import json, sys
import numpy as np
from hc_pooled import test
J = {}
for f in sys.argv[2:]: J.update({(f.split("compare_")[1][:-5], k): v for k, v in json.load(open(f)).items()})
A = dict(nb=(("nb5", "EEG"), ("nb5", "EEG_plus_heart"), ("nb5", "EEG_plus_heart_own_beats")), ucl=(("ucl", "EEG_g0"), ("ucl", "EEG_g0_plus_heart"), ("ucl", "EEG_g0_plus_heart_own_beats")), nat=(("nat", "EEG"), ("nat", "EEG_plus_heart"), None)); out = {}
for nm, j in (("saved beats", 1), ("own beats, NeuroBOLT and UCL", 2)):
    d, t = [], {}
    for s, q in A.items():
        if q[j] is None: continue
        e, b = J[q[0]]["people"], J[q[j]]["people"]; g = [b[p][0] - e[p][0] for p in e]; d += g; t[s] = dict(eeg=float(np.mean([v[0] for v in e.values()])), both=float(np.mean([v[0] for v in b.values()])), **test(g))
    out[nm] = dict(sets=t, pooled=test(d)); print(nm, {s: (round(v["eeg"], 4), round(v["both"], 4), round(v["mean"], 4), f"{v['up']}/{v['n']}") for s, v in t.items()}, "pooled", {k: round(v, 5) for k, v in out[nm]["pooled"].items()})
json.dump(out, open(sys.argv[1], "w"), indent=1)
