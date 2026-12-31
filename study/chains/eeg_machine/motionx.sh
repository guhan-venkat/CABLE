#!/bin/bash
# movement-shaped gaps when the EEG around them is lost as well: final step, with and without the heart, 12 members, Penn State rest
cd /data/code/model28; export EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 EEG2=/sleep/eeg2b OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OFFLINE=1 TASKS=motionx SHAMGAPS="[20]" EVID="[[0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032, 0.0064]]"
P="/data/env/bin/python -u"; O=/data/out/motionx; mkdir -p $O
$P fill.py C3 /sleep/out/h17/C3_tv $O/C3_with 9 all all tv; echo WITH $?
$P fill.py C3 /sleep/out/c/C3_tv $O/C3_without 9 all all tv; echo WITHOUT $?
echo MOTIONX_DONE
