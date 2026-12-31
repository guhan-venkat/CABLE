#!/bin/bash
# 64 regions and the global signal of the oddball data in new people: targets, CABLE (twelve members, training people alone, constant weights, as chosen in every fold for the seven signals), score against UnEBOLT
cd /data/code/model26z; export EVIDENCE=/data/ev116 FOLDS=/data/folds2 EEG2=/data/eeg116/final FMRI2=/data/fmri2 NAMES65=/data/evidence/bridge009/y65/names.txt OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; P=/data/env/bin/python; O=/data/out/c4/r65_to
$P regions64.py targets C4 > /data/out/r/r65_targets.log 2>&1 || { echo "EXIT 1 targets" >> /data/out/r/r65.log; exit 1; }
TARGETS=65 G0=1 $P -u cablea.py C4 $O ${1:-8} all all to > /data/out/r/r65.log 2>&1; echo "EXIT $? r65" >> /data/out/r/r65.log
cp /data/evidence/bridge009/y65/names.txt /data/ev116/bridge009/y65/names.txt 2>/dev/null
TARGETS=65 OMP_NUM_THREADS=3 $P regions64.py score C4 $O /data/out/une_c4 /data/out/res116/regions64_ds000116.json > /data/out/r/r65_score.txt 2>&1; echo R65_DONE >> /data/out/r/done
