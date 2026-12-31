#!/bin/bash
# part I: which recording adds how much, NATVIEW first day
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 10; done; }
export EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds OMP_NUM_THREADS=2; cd /data/code/body
need 14; /data/env/bin/python -u natview.py /data/out/i/body /data/out/g/nat /data/out/i/nat 2 > /data/logs/natin.log 2>&1; echo NATIN_DONE
need 14; /data/env/bin/python -u natview.py /data/out/i/body /data/out/g/nat /data/out/i/nat_eye 2 eye > /data/logs/natin_eye.log 2>&1; echo NATIN_EYE_DONE
