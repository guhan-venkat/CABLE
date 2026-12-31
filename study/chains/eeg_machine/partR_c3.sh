#!/bin/bash
# Part R on ds003768 rest: locked version and new start on this machine, same evidence and folds, all twelve members, training people alone
cd /data/code/model26z; export EVIDENCE=/data/lodo/ev FOLDS=/data/folds2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; P=/data/env/bin/python; O=/data/out/r; N=${1:-10}
START=1e9,1e9 INTER=1 $P -u cablea.py C3 $O/c3_to $N all all to > $O/c3_to.log 2>&1; echo "EXIT $?" >> $O/c3_to.log
$P -u cablea.py C3 $O/c3_base $N all all to > $O/c3_base.log 2>&1; echo "EXIT $?" >> $O/c3_base.log
OMP_NUM_THREADS=3 $P part_r.py C3 $O/res/ds003768.json base=cable:$O/c3_base start=cable:$O/c3_to > $O/res/ds003768.txt 2>&1; echo C3_DONE >> $O/done
