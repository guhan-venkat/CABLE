#!/bin/bash
# S11c: SIREN on voltage aligned per band (shrinkage .1), with the learning rate chosen for this input (1e-4), on the 54 test people; two jobs side by side
cd /data/code; export OMP_NUM_THREADS=2; P=/data/env/bin/python
$P -u align_arr.py /data/arr_c3/c3 /data/arr_ebs/c3 bands .1 4 > /data/logs/align_ebs_c3.log 2>&1
A="--arr /data/arr_ebs --input raw --lr 1e-4 --out /data/ebs_test"
$P -W ignore nets.py --net siren --split /data/code/gpu/splits.json --name 'nb|loso_*' $A > /data/logs/ebs_nb.log 2>&1 &
$P -W ignore nets.py --net siren --split /data/byrun/c3_folds.json --name 'c3|*' $A > /data/logs/ebs_c3.log 2>&1 &
wait; echo EBS_DONE > /data/logs/ebs.done
