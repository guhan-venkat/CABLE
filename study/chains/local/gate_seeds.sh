#!/bin/bash
# UnEBOLT on its own released split (18 training, 5 validation, 6 test scans; 64 regions, authors' settings, 20 epochs) with two further seeds; the first run (seed 12345) is une_gate64.npz
#   gate_seeds.sh SEED ... ; waits until the size tests on this machine have ended
cd /data/code/gpu; until [ $(grep -l EXIT /data/sweep/logs/test_morlet_{a,b,c}.log 2>/dev/null | wc -l) -ge 3 ]; do sleep 10; done
python3 - <<P
import json, os
n = sorted(f[:-4] for f in os.listdir("/data/arr/nb")); s = lambda who: [x for x in n if x.split("-")[0] in who]; te = s({"sub07", "sub11", "sub16", "sub18", "sub21"}); va = s({"sub06", "sub13", "sub15", "sub22"}); tr = [x for x in n if x not in te + va]
print(len(tr), len(va), len(te)); assert (len(tr), len(va), len(te)) == (18, 5, 6); json.dump(dict(train=tr, val=va, test=te), open("/data/splits/nb_released.json", "w"))
P
for s in "$@"; do /data/une/bin/python une_run.py nb released_$s /data/splits/nb_released.json /data/out/une_gate64_s$s.npz 64 $s 20 > /data/logs/une_gate_s$s.log 2>&1; echo "$(date -u +%H:%M) seed $s exit $?" >> /data/logs/gate_seeds.log; done; echo GATE_DONE >> /data/logs/gate_seeds.log
