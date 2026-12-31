"""the learning rate of one width (Part AA): mean r of the unseen development people, running average of the weights, patience 5, as in SIREN's own search
    python aa_pick.py OUT WIDTH        prints the best rate, then 1 if it is the outer one of those tried (smallest for a wide network, largest for a narrow one)"""
import sys; sys.argv, (out, w) = sys.argv[:1], sys.argv[1:]
import numpy as np, nets_tune as N
R = {}
for q in N.read("siren", out):
    if q["variant"] == "ema": R.setdefault(q["lr"], []).append(q["r"])
m = {k: float(np.mean(v)) for k, v in R.items()}; b = max(m, key=m.get); edge = min(m) if float(w) > 1 else max(m)
print(f"{b:g} {int(b == edge)}"); print({f"{k:g}": (round(v, 4), len(R[k])) for k, v in sorted(m.items())}, file=sys.stderr)
