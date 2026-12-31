#!/bin/bash
# V3 and V7: the linear model and the network with one hidden layer on the features without whitening (LEVEL=1) and trained without the global signal (SIX=1)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MODEL=/data/code/model30 SWAP=/data/code/swap; O=/home/ubuntu/w/v3; P="/data/env/bin/python -W ignore"; cd /data/code/controls2
for w in SIX LEVEL; do d=$(echo $w | tr A-Z a-z)
 env $w=1 EVIDENCE=/data/evidence $P swap_level.py C1a $O/grid_$d/C1a 6 all maps:est,maps:mlp > $O/log/grid_${d}_C1a.log 2>&1
 env $w=1 EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 $P swap_level.py C3 $O/grid_$d/C3 6 all maps:est,maps:mlp > $O/log/grid_${d}_C3.log 2>&1
 env $w=1 EVIDENCE=/data/ev116 FOLDS=/data/folds2 $P swap_level.py C4 $O/grid_$d/C4 6 all maps:est,maps:mlp > $O/log/grid_${d}_C4.log 2>&1
done; echo GRID_DONE
