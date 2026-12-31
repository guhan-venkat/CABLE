#!/bin/bash
# hub: ds000116 with later EEG and beats starts now; dev2 sets C, B, D follow the twelve members
bash /data/code/partQ_hub.sh > /data/logs/partQ_hub_start.log 2>&1 &
until [ $(ls /data/out/warm/full/fixed/parts /data/out/warm/full/base/parts | grep "npz" | grep -vc tmp) -ge 408 ]; do sleep 5; done; sleep 20
until [ $(free -g | awk 'NR==2 {print $7}') -ge 33 ]; do sleep 5; done
( cd /data/code/model26b; export EVIDENCE=/data/evidence OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTDIR=/data/out/warm/dev2_nb_dev17
for s in C B D; do /data/env/bin/python -u dev2.py set$s.json 9 > /data/logs/dev2_$s.log 2>&1; done; echo SETS_DONE >> /data/logs/dev2_D.log )
wait
