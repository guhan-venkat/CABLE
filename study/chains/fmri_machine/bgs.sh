#!/bin/bash
# bgs.sh LOG THREADS script args...   (swap test folder, repaired ds003768)
L=$1; N=$2; shift 2; cd /data/code/swap; export EVIDENCE=${EVIDENCE:-/data/evidence4} FOLDS=${FOLDS:-/data/folds2} MORLET=${MORLET:-/data/morlet4} MODEL=/data/code/model14 OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N
/data/env/bin/python -u "$@" > /data/logs/$L.log 2>&1; echo "EXIT $?" >> /data/logs/$L.log
