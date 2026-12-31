#!/bin/bash
cd /data/code/sleep; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; /data/env/bin/python spec.py $1 > /data/logs/spec.log 2>&1; echo "EXIT $?" >> /data/logs/spec.log
