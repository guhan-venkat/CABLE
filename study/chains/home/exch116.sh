#!/bin/bash
# Part U, ds000116: CABLE's maps for the networks, then SIREN and SPaRCNet on them (processors) and the grid of swap.py
export EVIDENCE=/data/ev116 FOLDS=/data/folds2 EEG2=/data/eeg116/final FMRI2=/data/fmri2 MORLET=/home/ubuntu/w/morlet_new BRIDGE009=/data/code/bridge009 NOLOCK=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=/home/ubuntu/w/exch; mkdir -p $W/log $W/nets116 $W/maps116 $W/code; P="/data/env/bin/python -W ignore"; cd $W/code
OMP_NUM_THREADS=2 $P nets_maps.py m01 c4 $W/maps116 > $W/log/maps116.log 2>&1; tail -n 1 $W/log/maps116.log
( cd /data/code/swap && OMP_NUM_THREADS=1 MODEL=/data/code/model14 $P -u swap.py C4 $W/swap116 6 all morlet:est,morlet:mlp,maps:est,maps:mlp > $W/log/swap116.log 2>&1 ) &
export OMP_NUM_THREADS=2
for n in siren sparcnet; do o="--lr .0003 --wd 2 --drop .3"; [ $n = sparcnet ] && o="--lr .01 --wd .5 --drop 0"
 for s in 42 2026 114514; do echo "$P cpu_nets.py nets.py --net $n --split /data/folds2/c4_folds.json --name c4* --seeds $s --input m01 --sizes cable --maps $W/maps116 --arr /sleep/arr116f --out $W/nets116 $o > $W/log/c4_${n}_$s.log 2>&1"; done; done | xargs -P 6 -d '\n' -n 1 bash -c
wait; echo EXCH116_DONE
