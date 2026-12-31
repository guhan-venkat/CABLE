#!/bin/bash
# the alignment arms at the two new sites with training on the development data alone, as in table 2
cd /data/code/controls2; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MODEL=/data/code/model30 EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 CHUNKS=1; P=/data/env/bin/python; W=/home/ubuntu/w
until [ $(free -g | awk "NR==2 {print \$7}") -ge 16 ]; do sleep 5; done
$P -u arms.py "ZS:nb>ucl" $W/arms/ZS1_ucl 3 own,raw,level,popw,fixed all to > ~/logs/arms_ZS1_ucl.log 2>&1
$P -u arms.py "ZS:nb>odd" $W/arms/ZS1_odd 3 own,raw,level,popw,fixed all to > ~/logs/arms_ZS1_odd.log 2>&1
echo ZS1_DONE > ~/logs/zs1.done
