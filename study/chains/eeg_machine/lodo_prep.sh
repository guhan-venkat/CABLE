#!/bin/bash
cd /data/code/lodo; export EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for d in "$@"; do /data/env/bin/python -u lodo.py prep /data/lodo/run $d; done
echo PREP_DONE "$@"
