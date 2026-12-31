#!/bin/bash
# Part Q, choice of the wait on 17 development people, first member: without the heart, then with it
cd /data/code/model24; export EVIDENCE=/data/evidence4 FOLDS=/data/folds2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2; O=/data/out/q/dev; mkdir -p $O
for a in 0 2 4 8 15; do ( AHEAD=$a /data/env/bin/python -u cablea.py nb_dev17 $O/a$a 3 all m01 tv > $O/a$a.log 2>&1 && AHEAD=$a HEART=$O/a$a /data/env/bin/python -u cablea.py nb_dev17 $O/h$a 3 all m01 tv > $O/h$a.log 2>&1; echo "EXIT $? $a" >> $O/done ) & done; wait; echo ALL >> $O/done
