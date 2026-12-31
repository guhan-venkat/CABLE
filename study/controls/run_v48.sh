#!/bin/bash
# V4 and V8 of the protocol on the machine with the development, Penn State and oddball data.        run_v48.sh distance|delays
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MODEL=/data/code/model31 SWAP=/data/code/swap; W=/home/ubuntu/w; O=$W/v48; mkdir -p $O; cd /data/code/controls2; P="/data/env/bin/python -W ignore -u"
if [ $1 = distance ]; then export OMP_NUM_THREADS=2
 EVIDENCE=/data/evidence $P distance.py C1a $O/distance_C1a.json & EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 $P distance.py C3 $O/distance_C3.json & EVIDENCE=/data/ev116 FOLDS=/data/folds2 $P distance.py C4 $O/distance_C4.json &
 for t in ucl odd; do EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 $P distance.py "ZS:nb>$t" $O/distance_ZS1_$t.json & EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 $P distance.py "ZS:nb+rest>$t" $O/distance_ZS_$t.json & done; wait
else export FINE=1 N_EMG=8
 for k in body body+g7; do
  LESS=$k OWN=/data/out/g/alone_C1a_to,$W/v1/all_nb EVIDENCE=/data/evidence $P delays.py C1a $O/delays_C1a_$k.json ${2:-4} > $O/delays_C1a_$k.log 2>&1 &
  LESS=$k OWN=/sleep/out/g/alone_C3_to,$W/v1/all_c3 EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 EEG2=/sleep/eeg2b FMRI2=/sleep/fmri2 $P delays.py C3 $O/delays_C3_$k.json ${2:-4} > $O/delays_C3_$k.log 2>&1 &
 done; wait; tail -n 1 $O/delays_*.log
fi
