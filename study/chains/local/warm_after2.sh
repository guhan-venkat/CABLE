#!/bin/bash
# one thing after another on the hub, so that memory is enough: twelve members (running) -> set B, C, D -> ds000116 with later EEG and beats
free_gb() { free -g | awk 'NR==2 {print $7}'; }
until [ $(ls /data/out/warm/full/fixed/parts /data/out/warm/full/base/parts | grep "npz" | grep -vc tmp) -ge 408 ]; do sleep 5; done; sleep 20
( cd /data/code/model26b; export EVIDENCE=/data/evidence OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTDIR=/data/out/warm/dev2_nb_dev17
for s in C B D; do /data/env/bin/python -u dev2.py set$s.json 10 > /data/logs/dev2_$s.log 2>&1; done; echo SETS_DONE >> /data/logs/dev2_D.log ) &
until [ $(free_gb) -ge 30 ]; do sleep 5; done; sleep 60; until [ $(free_gb) -ge 22 ]; do sleep 5; done
bash /data/code/partQ_hub.sh
wait
