#!/bin/bash
L=$1; N=$2; shift 2; cd /data/code/lab9; export EVIDENCE=${EVIDENCE:-/data/evidence} OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N
/data/env/bin/python -u "$@" > /data/logs/$L.log 2>&1; echo "EXIT $?" >> /data/logs/$L.log
