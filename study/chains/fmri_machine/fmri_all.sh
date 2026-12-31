#!/bin/bash
cd /data/code/fmri; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2
for s in rest sleep oddball; do /data/env/bin/python fmri2.py $s 15 > /data/logs/fmri2_$s.log 2>&1; echo "EXIT $?" >> /data/logs/fmri2_$s.log; done
