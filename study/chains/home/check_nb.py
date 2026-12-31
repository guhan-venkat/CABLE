"""cpu_nets.py against the stored runs of the graphics card: six folds of the NeuroBOLT data, mean of three trainings"""
import json, sys, numpy as np
from pathlib import Path
A, B, ARR = Path("/home/ubuntu/w/exch/netsnb"), Path("/data/out/nets_sizes/swap"), Path("/data/newsites/h3/arr/nb")
def corr(p, y): p, y = p - p.mean(0), y - y.mean(0); return float(((p * y).sum(0) / np.sqrt((p ** 2).sum(0) * (y ** 2).sum(0))).mean())
for n in ("siren_m01", "sparcnet_m01"):
    ra, rb, same, like = [], [], [], []
    for f in sorted((A / n).glob("nb_loso_sub0[1-6].npz")):
        a, b = np.load(f), np.load(B / n / f.name); ja, jb = (json.load(open(str(p)[:-4] + ".json")) for p in (f, B / n / f.name)); same.append(ja["data"] == jb["data"])
        for k in a.files:
            z = np.load(ARR / f"{k}.npz"); y = z["y65"][:, z["seven"]][12:].astype(float); ra.append(corr(a[k].astype(float), y)); rb.append(corr(b[k].astype(float), y)); like.append(np.mean([np.corrcoef(a[k][:, j], b[k][:, j])[0, 1] for j in range(7)]))
    print(n, "folds", len(same), "same data", all(same), "| r processors", round(np.mean(ra), 4), "graphics card", round(np.mean(rb), 4), "| scans", len(ra), "largest difference of a scan", round(float(np.abs(np.array(ra) - rb).max()), 4), "| r between the two predictions", round(float(np.mean(like)), 4))
