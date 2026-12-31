#!/bin/bash
# hub: whole data sets left out. Waits for memory and for the NATVIEW copy
need() { until [ $(free -g | awk 'NR==2 {print $7}') -ge $1 ]; do sleep 15; done; }
export EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2; cd /data/code/lodo
until grep -q "PREP fine dg" /data/logs/hub_q2.log; do sleep 10; done; echo DG_PREPARED
until [ -f /data/lodo/nat_ready ]; do sleep 10; done
need 12; /data/env/bin/python -u lodo.py prep /data/lodo/run nat; echo NAT_PREPARED
need 10; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /data/env/bin/python -u lodo.py run /data/lodo/run 6 nb+rest+dg+ucl+nat; echo LODO_ALL_DONE
