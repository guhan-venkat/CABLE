#!/bin/bash
# V3 and V7: inputs and targets, search of settings on the 17 development people, then all folds.       run_v3.sh prep|tune|grid|nets      (the machine with the stored voltages; NATVIEW: run_v3nat.sh)
export NOLOCK=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MODEL=/data/code/model30 SWAP=/data/code/swap BRIDGE009=/data/code/bridge009; W=/home/ubuntu/w; O=$W/v3; mkdir -p $O/log; P="/data/env/bin/python -W ignore"; K=/data/code/controls2
nb="EVIDENCE=/data/evidence"; c3="EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2"; c4="EVIDENCE=/data/ev116 FOLDS=/data/folds2"
if [ $1 = prep ]; then cd $K; export OMP_NUM_THREADS=4
  for w in arr7 arr6 lev; do for s in "C1a $nb" "C3 $c3" "C4 $c4"; do set -- $s; env ${@:2} $P level_maps.py $w $1 $O/$( [ $w = lev ] && echo maps || echo $w ) > $O/log/prep_${w}_$1.log 2>&1 & done; done
  ( cd $W/exch/code; env $c3 $P nets_maps.py m01 c3 $O/maps > $O/log/maps_c3.log 2>&1 ) & wait
  mkdir -p $O/maps/m01; ln -sfn $W/exch/mapsnb/m01/nb $O/maps/m01/nb; ln -sfn $W/exch/maps116/m01/c4 $O/maps/m01/c4; tail -qn 1 $O/log/prep_*.log $O/log/maps_c3.log; du -sh $O/maps $O/arr6
fi
