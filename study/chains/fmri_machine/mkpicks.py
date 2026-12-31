import json, numpy as np, sys, os
o = json.load(sys.stdin); d = "/data/out/i/pop_C1a_h100"; os.makedirs(d, exist_ok=True)
for s, p in o.items(): np.savez(f"{d}/{s}.npz", picked=json.dumps(dict(p, h=100.)))
print(len(o), "splits written")
