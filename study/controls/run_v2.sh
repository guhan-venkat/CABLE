#!/bin/bash
# V2: the two missing cells of the alignment grid (rawhp, popwfix) in NeuroBOLT, ds003768, ds000116 and at the two new sites, trained on one and on two sets
cd /data/code/controls2; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MODEL=/data/code/model30 FOLDS=/data/folds2; P="/data/env/bin/python -W ignore"; W=/home/ubuntu/w; L=$W/v2; mkdir -p $L
EVIDENCE=/data/evidence CHUNKS=4 $P -u arms.py C1a $W/arms/C1a 12 rawhp,popwfix all to > $L/C1a.log 2>&1
EVIDENCE=/sleep/evidence4 CHUNKS=3 $P -u arms.py C3 $W/arms/C3 12 rawhp,popwfix all to > $L/C3.log 2>&1
EVIDENCE=/data/ev116 CHUNKS=2 $P -u arms.py C4 $W/arms/C4 8 rawhp,popwfix all to > $L/C4.log 2>&1
for t in ucl odd; do for a in "ZS:nb ZS1" "ZS:nb+rest ZS"; do set -- $a; EVIDENCE=/data/ev_k2 CHUNKS=1 $P -u arms.py "$1>$t" $W/arms/$2_$t 2 rawhp,popwfix all to > $L/$2_$t.log 2>&1; done; done
echo V2_DONE > $L/done
