#!/bin/bash
# fs.sh LOG PROCS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
cd /data/code/fmri; /data/env/bin/python feat_sleep.py $2 > /data/logs/$1.log 2>&1; echo "EXIT $?" >> /data/logs/$1.log
