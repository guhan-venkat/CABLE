import numpy as np, json, collections
from engine import *
Z = np.load("/data/rev/ens_and_targets.npz"); D = "/data/nat"; g = lambda a, r: Z[f"{a}|{r}"]
def rs(p, y, s): return r7(p[:len(p) - s] if s >= 0 else p[-s:], y[s:] if s >= 0 else y[:len(y) + s])
S = range(-4, 5); a = {r: json.load(open(f"{D}/eeg/log/{r}.json")) for r in RUNS}
for r in RUNS:
    L = a[r]
    if L["from_"] == "gradients" and f"pop|{r}" in Z.files:
        v = [rs(g("pop", r), g("target", r), s) for s in S]; w = [rs(g("day", r), g("target", r), s) for s in S] if f"day|{r}" in Z.files else [np.nan] * 9
        print(f"{r:24s} triggers {L['n_trig']:4d} volumes {L['n_vol']:4d} first gradient {L['on_to_first']:+.4f} gradients {L['scan_TR']:.3f} TR  pop r {v[4]:.2f} best {S[int(np.argmax(v))]:+d} ({max(v):.2f}) day r {w[4]:.2f} best {S[int(np.nanargmax(w))] if np.isfinite(w).any() else 0:+d}")
x = np.array([l["on_to_first"] for l in a.values() if l["from_"] == "triggers"]); print("runs with triggers: first gradient before trigger 0, in volumes: median", np.median(x), "range", x.min(), x.max(), "far:", [(r, l["on_to_first"]) for r, l in a.items() if abs(l["on_to_first"] - np.median(x)) > .02])
y = np.array([l["scan_TR"] - l["n_vol"] for l in a.values()]); print("gradients last longer than the volumes by: median", np.median(y), "range", y.min(), y.max(), [(r, round(l["scan_TR"] - l["n_vol"], 3), l["from_"]) for r, l in a.items() if abs(l["scan_TR"] - l["n_vol"] - np.median(y)) > .05][:20])
print("fMRI volumes minus EEG volumes", collections.Counter(l["n_vol"] - l["n_vol_eeg"] for l in a.values()))
