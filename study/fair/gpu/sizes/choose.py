"""Part N, step 1: the best setting of each network with CABLE's sizes on the 17 development people, against its old setting with the old inputs. Mean r over the unseen people of six folds, each at the epoch chosen on the other
unseen group (nets_tune.read), running average of the weights, patience 5. Writes the options for nets.py to choice_NET.txt and all rows to partN_dev.json"""
import json, numpy as np
from nets_tune import read
out = {}
for net in ("sparcnet", "siren"):
    tab = {}
    for name, d in (("cable", "/data/out/tuneN"), ("unit", "/data/out/tuneN_unit")):
        for q in read(net, d):
            if q["variant"] == "ema": tab.setdefault((name, q["lr"], q["wd"], q["drop"]), []).append(q)
    rows = sorted(((float(np.mean([x["r"] for x in v])), float(np.mean([x["r"] for x in v if x["test"]])), k, len({x["fold"] for x in v})) for k, v in tab.items()), reverse=True); assert all(r[3] == 6 for r in rows), [r[3] for r in rows]
    best = next(r for r in rows if r[2][0] == "cable"); old = next(r for r in rows if r[2][0] == "unit"); use = best if best[0] >= old[0] else old
    print(net); [print(f"   {r[0]:.4f} (three test people of each fold {r[1]:.4f})  sizes {r[2][0]} lr {r[2][1]} wd {r[2][2]} dropout {r[2][3]}" + ("   <- used" if r is use else "")) for r in rows]
    open(f"choice_{net}.txt", "w").write(("--sizes cable " if use[2][0] == "cable" else "") + f"--lr {use[2][1]} --wd {use[2][2]} --drop {use[2][3]}")
    out[net] = dict(rows=[dict(r=r[0], r_test_people=r[1], sizes=r[2][0], lr=r[2][1], wd=r[2][2], drop=r[2][3]) for r in rows], used=dict(sizes=use[2][0], lr=use[2][1], wd=use[2][2], drop=use[2][3]))
json.dump(out, open("/data/out/tuneN/partN_dev.json", "w"), indent=1)
