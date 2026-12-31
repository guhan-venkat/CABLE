#!/bin/bash
# Part R on NATVIEW: the new start, all twelve members, training people alone; the same evidence and folds as the locked run /data/natm/out/to
cd /data/natg/code/model26; export EVIDENCE=/data/natm/ev FOLDS=/data/natm/folds OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 START=1e9,1e9 INTER=1
/data/env/bin/python -u cablea.py C3 /data/natm/out/to_start 6 all all to > /data/natm/logs/to_start.log 2>&1; echo "EXIT $?" >> /data/natm/logs/to_start.log
