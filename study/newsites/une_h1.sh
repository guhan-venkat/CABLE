#!/bin/bash
# UnEBOLT for H1 on the GPU machine: NeuroBOLT and UCL arrays under one set name (links), authors' code through ../fair/gpu/une_run.py, seed 12345, 20 epochs
#   setsid nohup bash une_h1.sh wait > /data/logs/ns_une_h1.log 2>&1 < /dev/null &        check: only the arrays; wait: start when the GPU has room and no other UnEBOLT job is there
A=/data/arr/nbucl; mkdir -p $A /data/newsites/une; for f in /data/arr/nb/*.npz /data/newsites/arr/ucl/*.npz; do ln -sfn $f $A/$(basename $f); done
/data/env/bin/python - <<'PY'
import json, numpy as np
q = json.load(open("/data/newsites/splits/une_h1.json")); n = [s for v in q.values() for s in v]; C = [np.load(f"/data/arr/nbucl/{s}.npz") for s in n]
c0, s0 = [str(x).lower() for x in C[0]["cols"]], C[0]["seven"].tolist()
for s, z in zip(n, C): assert [str(x).lower() for x in z["cols"]] == c0 and z["seven"].tolist() == s0 and z["eeg"].shape[0] == 26 and np.isfinite(z["eeg"]).all() and np.isfinite(z["y65"]).all() and z["ev"].min() >= 3200 and z["ev"].max() < z["eeg"].shape[1], s
sd = lambda v: [round(float(np.median([z["eeg"].std(1).mean() for s, z in zip(n, C) if s in v])), 1)]
print(len(n), "scans, same 65 columns in the same order, seven", s0, "| median SD of the EEG in uV: train", sd(q["train"]), "test", sd(q["test"]), "| SD of the targets: train", round(float(np.mean([z["y65"][12:].std(0).mean() for s, z in zip(n, C) if s in q["train"]])), 3), "test", round(float(np.mean([z["y65"][12:].std(0).mean() for s, z in zip(n, C) if s in q["test"]])), 3))
PY
[ $? = 0 ] || { echo CHECK_FAILED; exit 1; }
[ "$1" = check ] && exit 0
# wait: until 15 GB of GPU memory are free (peak of a run 13.6 GB) and no other UnEBOLT job of this machine is waiting or running
if [ "$1" = wait ]; then until ! pgrep -f "une_after.sh|c3w.sh|gpu/queue.sh|une_run.py|une_personal" > /dev/null && [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -ge 15000 ]; do sleep 10; done; fi; date -u
cd /data/code/gpu && /data/une/bin/python une_run.py nbucl h1 /data/newsites/splits/une_h1.json /data/newsites/une/h1.npz 65 12345 20; echo "NS_UNE_DONE $?"
