#!/bin/bash
# Part R on the hub: the new start, all twelve members, training people alone. Same evidence, folds and cleaned EEG as the locked runs c/held_to, newsites/cable_h1 and c4/to
cd /data/code/model26z; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 START=1e9,1e9 INTER=1; P=/data/env/bin/python; O=/data/out/r; mkdir -p $O; N=${1:-9}
need() { until [ $(free -g | awk 'NR==2 {print $7}') -ge $1 ]; do sleep 10; done; }
until grep -q SETS2_DONE /data/logs/dev2_E.log || ! kill -0 264360 2>/dev/null; do sleep 10; done; need 34
EVIDENCE=/data/evidence $P -u cablea.py nb_held $O/held_to $N all all to > $O/held_to.log 2>&1; echo "EXIT $?" >> $O/held_to.log
need 34; EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds G0=1 $P -u cablea.py "ZS:nb>ucl" $O/ucl_h1 $N all all to > $O/ucl_h1.log 2>&1; echo "EXIT $?" >> $O/ucl_h1.log
need 34; EVIDENCE=/data/ev116 FOLDS=/data/folds2 EEG2=/data/eeg116/final $P -u cablea.py C4 $O/c4_to $N all all to > $O/c4_to.log 2>&1; echo "EXIT $?" >> $O/c4_to.log
echo ALL >> $O/done
