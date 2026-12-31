#!/bin/bash
cd /data/code/model24; export EVIDENCE=/data/ev116 FOLDS=/data/folds2 EEG2=/data/eeg116/final FMRI2=/data/fmri2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 AHEAD=8; O=/data/out/q/test; mkdir -p $O; P="nice -n 10 /data/env/bin/python"
$P -u cablea.py C4 $O/C4 5 all all tv > $O/C4.log 2>&1 && HEART=$O/C4 $P -u cablea.py C4 $O/C4_h 5 all all tv > $O/C4_h.log 2>&1; echo "EXIT $? C4" >> $O/done
