"""Accuracy of every person with weights that move with alertness, with fixed weights and with the controls.
    python export_alert.py SET PREDICTIONS OUT.json
moving: the model as fixed; fixed: the same model without the alertness term; sham: alertness taken from other scans; level: the average of the scan's own alertness so far in place of the present value"""
import os, sys; sys.path[:0] = [os.getcwd(), "/data/code/cable2", "/data/code/bridge009"]      # run it from the folder of the model
from score import *
set_, new, out = sys.argv[1:4]; Y = {r["run"]: zs(r["Ynb"][FIRST:].astype(np.float64)) for r in runs_of(set_, ["cf2"])}; names = {"ens": "moving", "nostate": "fixed", "sham": "sham", "level": "level"}; N = {v: {} for v in names.values()}
for p in sorted(Path(new).glob("*.npz")):
    z = np.load(p)
    for k in z.files:
        if "|" in k and (c := k.split("|")[0]) in names: N[names[c]].setdefault(p.stem, {})[k.split("|", 1)[1]] = z[k]
P = {c: people(per_scan(d, Y)) for c, d in N.items()}; U = sorted(P["fixed"]); print(set_, len(U), "people")
for a, b in (("moving", "fixed"), ("moving", "sham"), ("moving", "level")): pair(P[a], P[b], f"{a} - {b}")
json.dump({"people": U, "r": {c: [np.round(d[u], 5).tolist() for u in U] for c, d in P.items() if set(d) >= set(U)}}, open(out, "w"))
