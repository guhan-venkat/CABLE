#!/bin/bash
# K2a once more for the five members whose parts came from the stopped run (101 of 102 scans)
D=/data/out/newsites/cable_k2a; for m in 01 02 03 04 06; do rm -f $D/parts/odd__m$m.npz; done; rm -f $D/odd.npz
export EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; cd /data/newsites/model
until [ $(free -g | awk 'NR==2 {print $7}') -ge 14 ]; do sleep 3; done
/data/env/bin/python -u cablea.py "ZS:nb>odd" $D 3 all all to > /data/logs/k2_cablea2.log 2>&1; echo "K2A_AGAIN $?"
