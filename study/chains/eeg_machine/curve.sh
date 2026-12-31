#!/bin/bash
# part H4: number of training people, after the whole-dataset run
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 10; done; }
export EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; cd /data/code/lodo2
until grep -q LODO_ALL_DONE /data/logs/hub_q3.log; do sleep 10; done
need 24; D=$(for d in 0 1 2; do for n in 8 16 32 64; do printf "n$n.$d,"; done; done | sed "s/,$//")
/data/env/bin/python -u lodo.py run /data/lodo/run 9 nb+rest+dg+ucl+nat $D maps:est,maps:ridge,maps:mlp; echo CURVE_DONE
