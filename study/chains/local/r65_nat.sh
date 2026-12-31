#!/bin/bash
# 64 regions and the global signal of NATVIEW in new people (first-day runs, training people alone, constant weights as chosen for the seven signals); starts after the twelve-member run with later data; scored when all UnEBOLT folds are there
until grep -q EXIT /data/natm/logs/htv_later.log 2>/dev/null; do sleep 15; done
cd /data/natg/code/model27; export EVIDENCE=/data/natm/ev FOLDS=/data/natm/folds FMRI2=/data/natm/fmri NAMES65=/data/natm/names65.txt OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4; P=/data/env/bin/python
TARGETS=65 G0=1 $P -u cablea.py C3 /data/natm/out/r65_to 4 all all to > /data/natm/logs/r65.log 2>&1; echo "EXIT $? r65" >> /data/natm/logs/r65.log
