#!/bin/bash
# S3: the development picks need the 12-member fit of the 17 development people again; then the fixed settings in three sets and at the new sites
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; P=/data/env/bin/python; W=/home/ubuntu/w
cd /data/code/model30; EVIDENCE=/data/evidence $P -u cablea.py nb_dev17 $W/dev17 9 all all tv > ~/logs/s3_dev.log 2>&1
cd /data/code/controls2; EVIDENCE=/data/evidence $P fixed.py C1a $W/res/fixed_neurobolt.json /data/out/c/C1a_to $W/dev17 > ~/logs/s3_C1a.log 2>&1
EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 $P fixed.py C3 $W/res/fixed_ds003768.json /sleep/out/c/C3_to $W/dev17 > ~/logs/s3_C3.log 2>&1
EVIDENCE=/data/ev116 FOLDS=/data/folds2 $P fixed.py C4 $W/res/fixed_ds000116.json /data/out/c4/to $W/dev17 > ~/logs/s3_C4.log 2>&1
echo S3_DONE > ~/logs/s3.done
