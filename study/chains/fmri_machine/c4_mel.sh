#!/bin/bash
# MEL network, second version, on ds000116 (Part K, P0): Morlet energies from the network files, then ridge and the average of five networks, scaled by the training people
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 5; done; }
export EVIDENCE=/data/evidence4 FOLDS=/data/folds2 MORLET=/data/morlet116; mkdir -p $MORLET
need 12; /data/code/bgf.sh k_morlet 1 simple.py cache /data/folds2/splits.json "c4|*"; tail -n 1 /data/logs/k_morlet.log
need 20; SCALE=train /data/code/bgf.sh k_mel2 1 corrected.py C4 /data/out/c/C4_mel2_train 8 mel2_mlp,mel2_ridge v26; tail -n 2 /data/logs/k_mel2.log
echo C4_MEL_DONE
