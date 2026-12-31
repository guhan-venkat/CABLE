#!/bin/bash
# bgv7.sh LOGNAME THREADS script args...   repaired ds003768 data; NeuroBOLT and UCL data linked in
L=$1; N=$2; shift 2; cd /data/code/model13
export EVIDENCE=${EVIDENCE:-/data/evidence3} FOLDS=${FOLDS:-/data/folds2} OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N
/data/env/bin/python "$@" > /data/logs/$L.log 2>&1; echo "EXIT $?" >> /data/logs/$L.log
