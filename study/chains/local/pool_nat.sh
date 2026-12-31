#!/bin/bash
# after the runs without the heart: sums of the NATVIEW features for the pooled weights, then the twelve members with the heart
until grep -q EXIT /data/natm/logs/tv.log; do sleep 3; done
cd /data/natg/code/release; mkdir -p /data/natg/pool
EVIDENCE=/data/natg/ev FOLDS=/data/natg/folds MODEL=/data/natg/code/model24 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /data/env/bin/python -u pool.py cov /data/natg/pool/covC nat 3 > /data/natg/logs/pool_cov.log 2>&1; echo "EXIT $?" >> /data/natg/logs/pool_cov.log
HEART=/data/natm/out/tv /data/natm/bgm.sh htv 3 cablea.py C3 /data/natm/out/htv 5 all all tv
