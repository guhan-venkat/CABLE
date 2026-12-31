#!/bin/bash
# bgv14.sh LOG THREADS script args...   (locked model folder, final data)
L=$1; N=$2; shift 2; cd /data/code/model14; export EVIDENCE=${EVIDENCE:-/data/evidence4} FOLDS=${FOLDS:-/data/folds2} OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N
/data/env/bin/python -u "$@" > /data/logs/$L.log 2>&1; echo "EXIT $?" >> /data/logs/$L.log
