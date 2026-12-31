#!/bin/bash
# heart rate alone with the validation people in the training (the same people as the rows "EEG" and "EEG and heart rate" of table 4), and CABLE with heart rate at the two new sites trained on the development data alone
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FOLDS=/data/folds2 SWAP=/data/code/swap; P=/data/env/bin/python; O=$HOME/w/alone_tv; mkdir -p $O; cd /data/code/model31
EVIDENCE=/sleep/evidence4 $P -u heart_alone.py C3sleep $O/sleep 6 tv both > $O/sleep.log 2>&1 &
EVIDENCE=/data/ev116 $P -u heart_alone.py C4 $O/odd 6 tv both > $O/odd.log 2>&1 &
export EVIDENCE=/data/ev_k2
HEART=/data/out/newsites/cable_h1 $P -u cablea.py "ZS:nb>ucl" $O/h1h 4 all all to > $O/h1h.log 2>&1 &
HEART=/data/out/newsites/cable_k2a $P -u cablea.py "ZS:nb>odd" $O/k2ah 4 all all to > $O/k2ah.log 2>&1 &
$P -u heart_alone.py "ZS:nb>ucl" $O/h1a 1 to both > $O/h1a.log 2>&1 &
$P -u heart_alone.py "ZS:nb>odd" $O/k2aa 1 to both > $O/k2aa.log 2>&1 &
wait; echo ALL_DONE > $O/done
