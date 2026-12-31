#!/bin/bash
# hub: jobs that wait for memory, one after another
need() { until [ $(free -g | awk 'NR==2 {print $7}') -ge $1 ]; do sleep 15; done; }
B=/data/code/bgv14.sh; O=/data/out/c; export EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds
mkdir -p /data/lodo/full && cp -r /shuttle/ev4/bridge009/ds003768 /data/lodo/full/ && ln -sfn /data/lodo/full/ds003768/cache3 /data/lodo/ev/bridge009/ds003768/cache3 && ls /data/lodo/ev/bridge009/ds003768/cache3/ | wc -l && echo REST_COPIED
need 12; cd /data/code/lodo; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /data/env/bin/python -u lodo.py prep /data/lodo/run dg; echo DG_PREPARED
need 18; $B c_ZS_ucl 1 cablea.py "ZS:nb+rest>ucl" $O/ZS_ucl 4 all all tv; echo UCL_POP_DONE
