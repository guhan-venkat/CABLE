"""r per person of stored predictions: signals and runs averaged as everywhere (r per scan and signal, mean of 7, scans averaged inside a person).
    EVIDENCE=... FOLDS=... python score_simple.py OUT.json NAME=SET=DIR=KEY ...      SET as in cablea.py; KEY the first part of the stored names (ens, nostate). OUT.json is added to"""
import json, os, sys; sys.path[:0] = [os.environ.get("MODEL", "/data/code/model31"), os.environ.get("SWAP", "/data/code/swap")]
from cablea import *
out = Path(sys.argv[1]); D = json.load(open(out)) if out.exists() else {}
for spec in sys.argv[2:]:
    name, set_, d, key = spec.split("="); Y = {r["run"]: (r["sub"], r["Ynb"][FIRST:].astype(float)) for r in runs_of(set_, ["cf2"])}; S = {}
    for f in sorted(Path(d).expanduser().glob("*.npz")):
        z = np.load(f)
        for k in z.files:
            if k.startswith(key + "|"): n = k.split("|", 1)[1]; S.setdefault(Y[n][0], []).append(corr(z[k].astype(float), Y[n][1]))
    D[name] = dict(set=set_, key=key, runs=sum(map(len, S.values())), people={s: [round(float(x), 5) for x in np.mean(v, 0)] for s, v in sorted(S.items())}); print(name, len(S), "people", D[name]["runs"], "runs", round(np.mean([np.mean(v[:7]) for v in D[name]["people"].values()]), 4), flush=True)
json.dump(D, open(out, "w"))
