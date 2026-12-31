#!/bin/bash
cd /data/code/sleep_rest; export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$1; mkdir -p /data/check/eeg /data/check/fmri /data/check/cache3
/data/env/bin/python sleep768.py $2 1 sub-01:1 > /data/logs/rest_$2.log 2>&1; echo "EXIT $?" >> /data/logs/rest_$2.log
