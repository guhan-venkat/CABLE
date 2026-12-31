#!/bin/bash
# heart and head movement of the past alone (the first version also read the 4 s after the volume), Penn State rest and the oddball data; and the check that the unchanged setting gives the stored predictions
set -e; rm -rf /data/code/model28; cp -r /data/code/model24 /data/code/model28; cd /data/code/model28
python3 - <<'PY'
p="baselines.py"; s=open(p).read(); a='ah = 5 if kind in ("body", "heart", "move", "eyemuscle") else 0'; assert s.count(a)==1
s=s.replace(a,'ah = int(os.environ.get("BODY_AHEAD", "5")) if kind in ("body", "heart", "move", "eyemuscle") else 0'); open(p,"w").write(s)
PY
P="/data/env/bin/python -u"; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 FOLDS=/data/folds2; O=/data/out/body0; mkdir -p $O
export EVIDENCE=/sleep/evidence4 EEG2=/sleep/eeg2b FMRI2=/sleep/fmri2
BODY_AHEAD=5 KINDS=body $P baselines.py C3 $O/C3_check 1 c3_00 tv
$P -c "
import numpy as np
a, b = np.load('$O/C3_check/body/c3_00.npz'), np.load('/sleep/out/c/C3_base/body/c3_00.npz'); print('check against the stored run: largest difference', max(float(np.abs(a[k] - b[k]).max()) for k in a.files), len(a.files), len(b.files))"
for v in tv to; do BODY_AHEAD=0 KINDS=body,heart,move $P baselines.py C3 $O/C3_$v 8 all $v; done
$P beyond.py C3 /sleep/out/c/C3_tv $O/C3_tv; $P beyond.py C3 /sleep/out/c/C3_to $O/C3_to
export EVIDENCE=/data/ev116 EEG2=/data/eeg116/final FMRI2=/data/fmri2
for v in tv to; do BODY_AHEAD=0 KINDS=body,heart,move $P baselines.py C4 $O/C4_$v 8 all $v; done
$P beyond.py C4 /data/out/c4/tv $O/C4_tv; $P beyond.py C4 /data/out/c4/to $O/C4_to; echo BODY_PAST_DONE
