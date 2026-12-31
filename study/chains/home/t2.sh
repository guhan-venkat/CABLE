#!/bin/bash
cd /data/code/controls; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MODEL=/data/code/model30; P=/data/env/bin/python
EVIDENCE=/data/evidence $P -u delays.py C1a ~/w/res/delays_C1a.json 7 > ~/logs/t2_C1a.log 2>&1
EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 $P -u delays.py C3 ~/w/res/delays_C3.json 7 > ~/logs/t2_C3.log 2>&1
