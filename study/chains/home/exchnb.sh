#!/bin/bash
# check of cpu_nets.py: six folds of the NeuroBOLT data again on processors, against the stored runs of the graphics card
export EVIDENCE=/data/evidence BRIDGE009=/data/code/bridge009 NOLOCK=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=/home/ubuntu/w/exch; mkdir -p $W/log $W/netsnb $W/mapsnb; P="/data/env/bin/python -W ignore"; cd $W/code
OMP_NUM_THREADS=2 $P nets_maps.py m01 nb $W/mapsnb > $W/log/mapsnb.log 2>&1; tail -n 1 $W/log/mapsnb.log
export OMP_NUM_THREADS=2
for n in siren sparcnet; do o="--lr .0003 --wd 2 --drop .3"; [ $n = sparcnet ] && o="--lr .01 --wd .5 --drop 0"
 for s in 42 2026 114514; do echo "$P cpu_nets.py nets.py --net $n --split /data/keep_1230/gpu5/code/gpu/splits.json --name 'nb|loso_sub0[1-6]' --seeds $s --input m01 --sizes cable --maps $W/mapsnb --arr /data/newsites/h3/arr --out $W/netsnb $o > $W/log/nb_${n}_$s.log 2>&1"; done; done | xargs -P 6 -d '\n' -n 1 bash -c
wait; echo EXCHNB_DONE
