#!/bin/bash
cd /data/code/controls2; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MODEL=/data/code/model30; P=/data/env/bin/python; W=/home/ubuntu/w/res
for k in body heart; do
LESS=$k EVIDENCE=/data/evidence $P -u delays.py C1a $W/delays_C1a_less_$k.json 6 > ~/logs/t2_C1a_$k.log 2>&1
LESS=$k EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 $P -u delays.py C3 $W/delays_C3_less_$k.json 6 > ~/logs/t2_C3_$k.log 2>&1
done
