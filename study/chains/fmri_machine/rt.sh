#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /data/code/fmri; /data/env/bin/python retarget.py $1 $2 > /data/logs/retarget_$1.log 2>&1; echo "EXIT $?" >> /data/logs/retarget_$1.log
