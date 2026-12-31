#!/bin/bash
cd /data/code/model26b; export EVIDENCE=/data/evidence OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTDIR=/data/out/warm/dev2_nb_dev17
for s in C B D; do /data/env/bin/python -u dev2.py set$s.json 9 > /data/logs/dev2_$s.log 2>&1; done; echo SETS_DONE >> /data/logs/dev2_D.log
