#!/bin/bash
# MEL network, second version, on ds000116 (Part K, P0): ridge and the average of five networks on Morlet energies of 16 s, scaled by the training people
until [ $(free -g | awk "NR==2 {print \$7}") -ge 22 ]; do sleep 5; done
export EVIDENCE=/data/ev116 FOLDS=/data/folds2 MORLET=/data/morlet116; SCALE=train /data/code/bgf.sh k_mel2 1 corrected.py C4 /data/out/c4/mel2 6 mel2_mlp,mel2_ridge v26; tail -n 2 /data/logs/k_mel2.log; echo C4_MEL_DONE
