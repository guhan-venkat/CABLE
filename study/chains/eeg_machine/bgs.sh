#!/bin/bash
# bgs.sh LOG THREADS script args...   (swap test folder)
L=$1; N=$2; shift 2; cd /data/code/swap; export EVIDENCE=${EVIDENCE:-/data/evidence} FOLDS=${FOLDS:-/data/code/bridge009/results} MORLET=${MORLET:-/data/bench/morlet} MODEL=/data/code/model14 OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N
/data/env/bin/python -u "$@" > /data/logs/$L.log 2>&1; echo "EXIT $?" >> /data/logs/$L.log
