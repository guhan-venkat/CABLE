"""The two heart numbers after scaling: mine (saved beats) and mine (own beats) against the project's, r over the grid points that reach a scored volume (from 1.2 s on), per scan.      python hc_inputs.py SET ..."""
import json, sys
sys.path.insert(0, "/data/code/model18")
import numpy as np
import heart, cablea
import hc_core as c

out = {}
for d in sys.argv[1:]:
    runs = {r["run"]: r for r in cablea.source(d, ["cf2"])}; HR = {k: heart.rows(r)[:, :2] for k, r in runs.items()}; pop = np.mean([x.var(0) for x in HR.values()], 0); T = {k: heart.causal(x, pop) for k, x in HR.items()}; o = {}
    for w, root in (("saved", c.EV / "heart"), ("own", c.OUT / "beats")):
        if not (root / d).exists(): continue
        X = {k: c.hold(c.heart_numbers(np.load(root / d / f"{k}.npz")["t"], len(T[k]))) for k in T}; var = c.heart_var(list(X.values())); Z = {k: c.heart_z(x, var) for k, x in X.items()}
        q = {k: c.corr(Z[k][1:], T[k][1:]) for k in T}; a = np.array(list(q.values())); raw = {k: [float(np.nanmedian(np.abs(X[k][:, j] - HR[k][:, j]))) for j in (0, 1)] for k in T}
        o[w] = dict(rate=dict(median=float(np.median(a[:, 0])), lowest=float(a[:, 0].min()), scan=list(q)[int(a[:, 0].argmin())]), spread=dict(median=float(np.median(a[:, 1])), lowest=float(a[:, 1].min()), scan=list(q)[int(a[:, 1].argmin())]), low=sorted(((k, round(float(v[0]), 3), round(float(v[1]), 3)) for k, v in q.items()), key=lambda x: min(x[1:]))[:5])
        print(d, w, "rate median %.4f lowest %.4f (%s) | spread median %.4f lowest %.4f (%s)" % (*list(o[w]["rate"].values()), *list(o[w]["spread"].values())), "| lowest scans", o[w]["low"], flush=True)
    sd = {k: round(float(np.exp(np.median(HR[k][:, 1]))) * 1000) for k in T}; o["usual_spread_ms"] = dict(sorted(sd.items(), key=lambda x: x[1])[:4]); print("   smallest usual spread of the intervals (ms, with the 5 ms):", o["usual_spread_ms"]); out[d] = o
(c.OUT / f"inputs_{'_'.join(sys.argv[1:])}.json").write_text(json.dumps(out, indent=1))
