#!/bin/bash
# S1: pretrained features, choice of window and layer on the 17 development people. S2 in the other data sets and at the two new sites
cd /data/code/controls; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=/home/ubuntu/pylib; P=/data/env/bin/python
while pgrep -x run2.sh > /dev/null; do sleep 3; done
$P -u labram_feats.py nb 15 4,8 4,8,12 > ~/logs/labram_nb.log 2>&1
EVIDENCE=/data/evidence CHUNKS=2 $P -u arms.py nb_dev17 ~/w/arms/dev 12 lab_4_4,lab_4_8,lab_4_12,lab_8_4,lab_8_8,lab_8_12,own all > ~/logs/arms_dev.log 2>&1
$P -u labram_feats.py rest 15 4,8 4,8,12 > ~/logs/labram_rest.log 2>&1
export FOLDS=/data/folds2
EVIDENCE=/sleep/evidence4 CHUNKS=3 $P -u arms.py C3 ~/w/arms/C3 15 own,level,raw,fixed,popw all to > ~/logs/arms_C3.log 2>&1
EVIDENCE=/data/ev116 CHUNKS=2 $P -u arms.py C4 ~/w/arms/C4 15 own,level,raw,fixed,popw all to > ~/logs/arms_C4.log 2>&1
for t in ucl odd; do EVIDENCE=/data/ev_k2 $P -u arms.py "ZS:nb+rest>$t" ~/w/arms/ZS_$t 5 own,level,raw,fixed,popw all to > ~/logs/arms_ZS_$t.log 2>&1; done
