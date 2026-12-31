#!/bin/bash
cd /data/code/cable2
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
/data/env/bin/python prep.py "$@" > /data/logs/prep_$1.log 2>&1
