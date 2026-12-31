#!/bin/bash
# development: does the alertness term want component scores centred on the recording's own past when the main term has a fixed reference? 12 members, one setting per g
cd /data/code/model26c; export EVIDENCE=/data/evidence OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 START=1e9,1e9 INTER=1 GRIDSET=0:3000,0.3:3000
/data/env/bin/python -u cablea.py nb_dev17 /data/out/warm/full/inter 9 all all tv > /data/out/warm/full/inter.log 2>&1; echo INTER_DONE >> /data/out/warm/full/inter.log
