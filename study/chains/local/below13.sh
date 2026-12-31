#!/bin/bash
# entry 150: EEG below 13 Hz alone, beside the stored fits on all rhythms and above 13 Hz
export MODEL=/data/code/model30 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2; P=/data/env/bin/python; cd /data/code/controls2
EVIDENCE=/data/evidence $P -u ablate.py C1a /data/out/swap/slow_C1a 7 below13 all to > /tmp/slow_C1a.log 2>&1 &
EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 EEG2=/sleep/eeg2b $P -u ablate.py C3 /sleep/out/swap/slow_C3 7 below13 all to > /tmp/slow_C3.log 2>&1 &
wait; echo SLOW_DONE >> /tmp/slow_C1a.log
