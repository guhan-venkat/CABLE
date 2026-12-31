#!/bin/bash
# what the 22 people of NATVIEW add to the pooled weights, for the components of all sets; then only the penalty that is used, upper triangles, for the way to the hub
until [ "$(ls /data/out/pool/pca5 /data/out/pool/pca6 2>/dev/null | grep -c npz)" = 24 ] && [ -e /data/out/pool/ready ]; do sleep 3; done
cd /data/natg/code/release; export EVIDENCE=/data/natg/ev FOLDS=/data/natg/folds MODEL=/data/natg/code/model24 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4; P="/data/env/bin/python -u"; L=/data/natg/logs/pool_sums.log
{ $P pool.py sums /data/natg/pool/nat6 nat 1 /data/out/pool/pca6; echo "EXIT $? nat6"; $P pool.py sums /data/natg/pool/nat5 nat 1 /data/out/pool/pca5; echo "EXIT $? nat5"; } > $L 2>&1
$P - <<'PY'
import numpy as np
from pathlib import Path
W = Path("/data/natg/pool"); (W / "thin").mkdir(exist_ok=True)
for d, h in (("nat6", 0), ("nat5", 100)):
    out = {}
    for f in sorted((W / d).glob("m*.npz")):
        z = np.load(f); A = z[f"A|1000|{h}"]; assert abs(A - A.T).max() < 1e-6 * abs(A).max(), f; i = np.triu_indices(len(A)); out |= {f"{f.stem}.A": ((A + A.T) / 2)[i], f"{f.stem}.b": z[f"b|1000|{h}"], f"{f.stem}.people": z["people"], f"{f.stem}.scans": z["scans"]}
    np.savez(W / "thin" / f"{d}.npz", **out); print(d, len(out))
PY
echo "EXIT $? thin" >> $L
