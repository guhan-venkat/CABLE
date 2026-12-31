#!/bin/bash
# bgv15.sh LOG THREADS script args...   (model with the heart as a second input; HEART=1 switches it on)
L=$1; N=$2; shift 2; cd /data/code/model18; if [ -d /data/evidence4 ]; then export EVIDENCE=${EVIDENCE:-/data/evidence4} FOLDS=${FOLDS:-/data/folds2}; else export EVIDENCE=${EVIDENCE:-/data/evidence}; fi
export EEG2=${EEG2:-/data/eeg2b} OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N
/data/env/bin/python -u "$@" > /data/logs/$L.log 2>&1; echo "EXIT $?" >> /data/logs/$L.log
