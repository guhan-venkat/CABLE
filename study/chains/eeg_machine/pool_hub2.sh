#!/bin/bash
# weights of the release: components over all six sets (EEG alone) and over the five sets with heartbeats, then what each person of the hub's sets adds to the normal equations
cd /data/code/release; export MODEL=/data/code/model24 EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 EEG2=/data/eeg116/final OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4; P="/data/env/bin/python -u"; W=/data/out/pool; L=/data/logs/pool2.log
{ $P pool.py pca $W/pca6 $W/covA $W/covB $W/covC $W/covD && rm -f $W/pca6/heart.json
  $P pool.py pca $W/pca5 $W/covA $W/covB $W/covC
  $P pool.py sums $W/hub6 nb+rest+ucl+odd+dg 5 $W/pca6; echo "EXIT $? sums6"
  $P pool.py sums $W/hub5 nb+rest+ucl+odd 5 $W/pca5; echo "EXIT $? sums5"; } > $L 2>&1
