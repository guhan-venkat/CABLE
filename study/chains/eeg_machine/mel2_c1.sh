#!/bin/bash
export EVIDENCE=/data/evidence FOLDS=/data/code/bridge009/results MORLET=/data/bench/morlet
SCALE=train /data/code/bgf.sh c_C1a_mel2 1 corrected.py C1a /data/out/c/C1a_mel2 12 mel2_mlp,mel2_ridge v26
SCALE=train /data/code/bgf.sh c_C1b_mel2 1 corrected.py C1b /data/out/c/C1b_mel2 12 mel2_mlp,mel2_ridge v26
echo MEL2_DONE
