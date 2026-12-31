#!/bin/bash
cd /data/code/controls2; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MODEL=/data/code/model30 EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 BYRUN=/home/ubuntu/w/byrun/c3_byrun.json; P=/data/env/bin/python; W=/home/ubuntu/w
until [ $(free -g | awk "NR==2 {print \$7}") -ge 16 ]; do sleep 5; done
$P -u byrun.py linear $BYRUN $W/byrun 3 > ~/logs/byrun_lin.log 2>&1
