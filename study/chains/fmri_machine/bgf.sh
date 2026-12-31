#!/bin/bash
# bgf.sh LOG THREADS script args...   (fair folder)
L=$1; N=$2; shift 2; cd /data/code/jne/fair; export EVIDENCE=${EVIDENCE:-/data/evidence3} FOLDS=${FOLDS:-/data/folds2} MORLET=${MORLET:-/data/morlet3} OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N
${PY:-/data/env/bin/python} -u "$@" > /data/logs/$L.log 2>&1; echo "EXIT $?" >> /data/logs/$L.log
