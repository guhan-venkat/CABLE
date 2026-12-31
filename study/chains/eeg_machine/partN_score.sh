#!/bin/bash
# Part N on the hub: networks on CABLE's maps in CABLE's component sizes, scored with the scripts of parts D, H3 and L1.   partN_score.sh swap|h3
N=/data/out/nets_sizes; P=/data/env/bin/python; O=/data/out/resN; mkdir -p $O; export OMP_NUM_THREADS=6 MODEL=/data/code/model24
if [ "$1" = swap ]; then
  for s in nb c3; do old=/data/out/nets_pull/nets_test; [ $s = c3 ] && old=/data/out/nets_pull/nets_c3; rm -rf /data/out/nets_new/$s; mkdir -p /data/out/nets_new/$s
    for n in siren sparcnet siren_ea sparcnet_ea; do [ -d $old/$n ] && ln -s $old/$n /data/out/nets_new/$s/$n; done
    for n in siren_m01 sparcnet_m01; do mkdir -p /data/out/nets_new/$s/$n; ln -s $N/swap/$n/${s}_*.npz /data/out/nets_new/$s/$n/; done; done
  cd /data/code/swap; mkdir -p /data/out/swap/none
  for g in "" 1; do t=${g:+_ng}; export NOGLOBAL=$g
    EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 NETS_C3=/data/out/nets_new/c3 OUT=$O/C3new$t.json $P /data/code/score24/score_swap.py /data/out/swap/none=C3 > $O/C3new$t.txt 2>&1
    EVIDENCE=/data/evidence NETS_C1a=/data/out/nets_new/nb OUT=$O/both_people$t.json $P /data/code/score24/score_swap.py /data/out/swap/C3_people$t.json $O/C3new$t.json /data/out/swap/C1a=C1a > $O/swap$t.txt 2>&1
  done; echo SWAP_SCORED
else
  R=/data/out/newsitesN; mkdir -p $R/nets_h3; for n in siren_m01 sparcnet_m01; do ln -sfn $N/h3/$n $R/nets_h3/$n; done
  $P /data/newsites/code/score.py h3 $R $O/newsites_h3.json > $O/h3.txt 2>&1
  cd /data/code/lodo; EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 SWAP=/data/code/swap $P /data/code/k2/score_l1.py /data/lodo/run6 $O/newsites_l1.json siren=$N/h3/siren_m01/h3_odd.npz sparcnet=$N/h3/sparcnet_m01/h3_odd.npz > $O/l1.txt 2>&1; echo H3_SCORED
fi
