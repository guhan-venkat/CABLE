#!/bin/bash
# sets C and D once the runs with all twelve members are done and there is memory
until [ $(ls /data/out/warm/full/fixed/parts | grep -v tmp | wc -l) -ge 204 ]; do sleep 5; done
cd /data/code/model26b; export EVIDENCE=/data/evidence OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTDIR=/data/out/warm/dev2_nb_dev17
/data/env/bin/python -u dev2.py setC.json 14 > /data/logs/dev2_C.log 2>&1; /data/env/bin/python -u dev2.py setD.json 14 > /data/logs/dev2_D.log 2>&1
