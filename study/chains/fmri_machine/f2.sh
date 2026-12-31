#!/bin/bash
# f2.sh LOG THREADS SET PROCS [people]
L=$1; N=$2; shift 2; cd /data/code/fmri; export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$N
/data/env/bin/python fmri2.py "$@" > /data/logs/$L.log 2>&1; echo "EXIT $?" >> /data/logs/$L.log
