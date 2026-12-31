#!/bin/bash
# MEL ridge of the second fit (the one of the other sets) on Penn State rest: accuracy, without the heart, without the global signal
cd /data/code/model24; export EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 EEG2=/sleep/eeg2b OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2; P=/data/env/bin/python; O=/data/out/ridge2; mkdir -p $O
A="cable=cable:/sleep/out/c/C3_to siren=net:/sleep/out/nets_pull/nets_c3/siren sparcnet=net:/sleep/out/nets_pull/nets_c3/sparcnet mel2=fair:/sleep/out/c/C3_mel2_train:mel2_mlp mel2ridge=fair:/sleep/out/c/C3_mel2_train:mel2_ridge unebolt=une:/sleep/out/une_c3"
OUT=$O/new_people_ds003768.json $P versus.py C3 all $A; echo A $?
$P noheart.py C3 $O/noheart_ds003768.json $A; echo B $?
P2=/data/code/score24/noglobal.py; $P noglobal.py C3 $O/noglobal_ds003768.json $A; echo C $?
echo RIDGE_DONE
