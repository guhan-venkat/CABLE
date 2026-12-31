#!/bin/bash
# NATVIEW, all twelve members, output 6.4 s later (Part Q used the first member): EEG alone, then with the heart. g = 0, as picked in every fold of the past-only run. Starts when the run of Part R has ended
until grep -q EXIT /data/natm/logs/to_start.log; do sleep 10; done
cd /data/natg/code/model26; export EVIDENCE=/data/natm/ev FOLDS=/data/natm/folds OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 AHEAD=8 G0=1; P=/data/env/bin/python
$P -u cablea.py C3 /data/natm/out/tv_later 4 all all tv > /data/natm/logs/tv_later.log 2>&1; echo "EXIT $?" >> /data/natm/logs/tv_later.log
HEART=/data/natm/out/tv_later $P -u cablea.py C3 /data/natm/out/htv_later 4 all all tv > /data/natm/logs/htv_later.log 2>&1; echo "EXIT $?" >> /data/natm/logs/htv_later.log
