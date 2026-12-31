"""My locked predictions beside the project's saved ones.
    python hc_compare.py OUT.json LABEL:MYFILE:MYKEY:THEIR_DIR:THEIR_KEY:SET ..."""
import json, sys
from pathlib import Path
import numpy as np
import hc_core as c
from hc_mine import score, targets

out = {}
for a in sys.argv[2:]:
    lab, mf, mk, td, tk, d = a.split(":"); Y, P = targets([d]); z = np.load(c.OUT / mf); A = {k.split("|")[1]: z[k].astype(np.float64) for k in z.files if k.split("|")[0] == mk}; B = {}
    for f in sorted(Path(td).glob("*.npz")):
        q = np.load(f)
        for k in q.files:
            if k.split("|")[0] == tk and "|" in k: n = k.split("|")[1]; B[n if ":" in n else f"{d}:{n}"] = q[k].astype(np.float64)
    ks = [k for k in A if k in B]; assert ks, (list(A)[:2], list(B)[:2]); agree = {k: c.corr(A[k] if A[k].ndim == 2 else A[k].mean(0), B[k] if B[k].ndim == 2 else B[k].mean(0)) for k in ks}
    ra, rb = (c.per_person({k: score(x[k], Y[k]) for k in ks}, P) for x in (A, B)); size = np.mean([np.std(A[k] if A[k].ndim == 2 else A[k].mean(0), axis=0).mean() / np.std(B[k] if B[k].ndim == 2 else B[k].mean(0), axis=0).mean() for k in ks]); v = np.array([x.mean() for x in agree.values()])
    out[lab] = dict(scans=len(ks), only_mine=len(A) - len(ks), only_theirs=len(set(B) - set(A)), agreement_mean=float(v.mean()), agreement_lowest_scan=float(v.min()), lowest=ks[int(v.argmin())], mine=float(np.mean(list(ra.values()))), theirs=float(np.mean(list(rb.values()))), largest_person_difference=float(max(abs(ra[p] - rb[p]) for p in ra)), size_ratio=float(size), people={p: [round(ra[p], 7), round(rb[p], 7)] for p in ra})
    print(f"{lab:34s} scans {len(ks):3d}  agreement mean {v.mean():.4f} lowest {v.min():.4f} ({ks[int(v.argmin())]})  r mine {out[lab]['mine']:.4f} theirs {out[lab]['theirs']:.4f}  largest difference of a person {out[lab]['largest_person_difference']:.4f}  size {size:.3f}", flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
