#!/bin/bash
# bg.sh LOGNAME THREADS script args...
L=$1; N=$2; shift 2; cd /data/code/cable3
export EVIDENCE=/data/evidence OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N
/data/env/bin/python "$@" > /data/logs/$L.log 2>&1; echo "EXIT $?" >> /data/logs/$L.log
