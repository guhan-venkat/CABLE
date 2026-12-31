#!/bin/bash
# on the hub: NATVIEW's part back into full matrices, then the two sets of weights
cd /data/code/release; export MODEL=/data/code/model24 EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 EEG2=/data/eeg116/final OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8; P="/data/env/bin/python -u"; W=/data/out/pool
$P - <<'PY'
import numpy as np
from pathlib import Path
W = Path("/data/out/pool")
for d, h in (("nat6", 0), ("nat5", 100)):
    z = np.load(W / "thin" / f"{d}.npz"); (W / d).mkdir(exist_ok=True)
    for m in [f"m{i:02d}" for i in range(1, 13)]:
        b = z[f"{m}.b"]; n = len(b); A = np.zeros((n, n)); A[np.triu_indices(n)] = z[f"{m}.A"]; A = A + np.triu(A, 1).T; np.savez(W / d / f"{m}.npz", **{f"A|1000|{h}": A, f"b|1000|{h}": b, "people": z[f"{m}.people"], "scans": z[f"{m}.scans"]})
    print(d, "restored", n)
PY
$P pool.py solve $W/cable_eeg.npz $W/pca6 1000 0 $W/hub6 $W/nat6
$P pool.py solve $W/cable_eeg_heart.npz $W/pca5 1000 100 $W/hub5 $W/nat5
