#!/bin/bash
# after the energies: the development picks for S3 (12 members), S1 on the test people, T3, T2
until [ -f ~/logs/mor.done ]; do sleep 3; done
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2; P=/data/env/bin/python; W=/home/ubuntu/w
cd /data/code/controls; export PYTHONPATH=/home/ubuntu/pylib
EVIDENCE=/data/evidence CHUNKS=4 $P -u arms.py C1a $W/arms/C1a 4 lab_4_12 all to > ~/logs/arms_lab_C1a.log 2>&1 &
EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 CHUNKS=4 $P -u arms.py C3 $W/arms/C3 4 lab_4_12 all to > ~/logs/arms_lab_C3.log 2>&1 &
cd /data/code/fair30; export SCALE=train
MORLET=/data/bench/morlet24 EVIDENCE=/data/evidence FOLDS=/data/code/bridge009/results $P -u corrected.py C1a $W/mel24/C1a 5 mel2_mlp,mel2_ridge v26 > ~/logs/mel24_C1a.log 2>&1
MORLET=$W/morlet24 EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 $P -u corrected.py C3 $W/mel24/C3 6 mel2_mlp,mel2_ridge v26 > ~/logs/mel24_C3.log 2>&1
MORLET=$W/morlet24 EVIDENCE=/data/ev116 FOLDS=/data/folds2 $P -u corrected.py C4 $W/mel24/C4 6 mel2_mlp,mel2_ridge v26 > ~/logs/mel24_C4.log 2>&1
wait; echo NEXT2_DONE > ~/logs/next2.done
