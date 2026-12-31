#!/bin/bash
cd /data/code/model26b; export EVIDENCE=/data/evidence OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUTDIR=/data/out/warm/dev2_nb_dev17 /data/env/bin/python -u dev2.py setD.json 5 > /data/logs/dev2_D.log 2>&1
until [ $(free -g | awk 'NR==2 {print $7}') -ge 30 ]; do sleep 10; done
SET=dgdev OUTDIR=/data/out/warm/dev2_dgdev /data/env/bin/python -u dev2.py setE.json 5 > /data/logs/dev2_E.log 2>&1; echo SETS2_DONE >> /data/logs/dev2_E.log
