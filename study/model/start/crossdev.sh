#!/bin/bash
# development: does a fixed or a slowly fading reference survive a change of site? Train on one development set, predict the other (NeuroBOLT data <-> ds006040); first member, weights fixed over alertness
cd /data/code/model26z; export EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 G0=1; P=/data/env/bin/python; O=/data/out/r/cross; mkdir -p $O
for v in base: fixed:1e9,1e9 mean:1e9,0.001 sd:0.001,1e9 a75:75,75 a225:225,225 a225m:225,0.001 a700:700,700; do n=${v%%:*}; s=${v#*:}
 for z in "nb>dg" "dg>nb"; do d=$O/${n}_${z/>/_}; START=$s $P -u cablea.py "ZS:$z" $d 1 all m01 tv > $d.log 2>&1; done; done
for z in "nb>dg" "dg>nb"; do t=${z/>/_}; ONLY=dev $P part_r.py "ZS:$z" $O/$t.json base=nostate:$O/base_$t $(for n in fixed mean sd a75 a225 a225m a700; do echo $n=nostate:$O/${n}_$t; done) > $O/$t.txt 2>&1; done; echo CROSS_DONE >> $O/done
