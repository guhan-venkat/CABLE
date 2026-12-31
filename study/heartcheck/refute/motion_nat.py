import numpy as np; from pathlib import Path; import os
O = Path("/data/out/heartcheck/refute"); keep = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nat_runs.txt")).read().split(); S = {}
for n in keep:
    f = Path(f"/data/nat/fmri/{n}.npz")
    if not f.exists(): print("no fmri file", n); continue
    z = np.load(f, allow_pickle=True); S[f"{n}|fd"] = z["fd"].astype(np.float32); S[f"{n}|motion"] = z["motion"].astype(np.float32)
    b = Path(f"/data/nat/body/{n}.npz")
    if b.exists():
        q = np.load(b, allow_pickle=True)
        for k in ("breath", "eye"):
            if k in q.files and q[k].ndim == 2: S[f"{n}|{k}"] = q[k].astype(np.float32)
np.savez(O / "nat_extra.npz", **S); print(len(keep), "runs", len([k for k in S if k.endswith("|fd")]), "fd", len([k for k in S if k.endswith("|breath")]), "breath", len([k for k in S if k.endswith("|eye")]), "eye"); fd = np.concatenate([v for k, v in S.items() if k.endswith("|fd")]); print("fd mean", fd.mean(), "share below .2:", (fd < .2).mean())
