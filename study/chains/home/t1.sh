#!/bin/bash
# T1: simple EEG numbers as a reference, all sets on this machine, training people alone
cd /data/code/model30; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KINDS=loudness,drowsy; P=/data/env/bin/python; O=/home/ubuntu/w/simple
EVIDENCE=/data/evidence $P -u baselines.py C1a $O/C1a 6 all to > ~/logs/t1_C1a.log 2>&1
EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 $P -u baselines.py C3 $O/C3 6 all to > ~/logs/t1_C3.log 2>&1
EVIDENCE=/data/ev116 FOLDS=/data/folds2 $P -u baselines.py C4 $O/C4 6 all to > ~/logs/t1_C4.log 2>&1
for t in "nb>ucl" "nb>odd" "nb+rest>ucl" "nb+rest>odd"; do EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 $P -u baselines.py "ZS:$t" "$O/ZS_${t//>/_}" 2 all to > "$HOME/logs/t1_ZS_${t//>/_}.log" 2>&1; done; echo T1_DONE > ~/logs/t1.done
