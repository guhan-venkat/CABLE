#!/bin/bash
# scores of Part U, ds000116
export EVIDENCE=/data/ev116 FOLDS=/data/folds2 EEG2=/data/eeg116/final FMRI2=/data/fmri2 MODEL=/data/code/model14 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
W=/home/ubuntu/w/exch; P="/data/env/bin/python -W ignore"; mkdir -p $W/res $W/all116; O=/data/out/nets_pull/nets_c4
for n in siren sparcnet; do ln -sfn $O/$n $W/all116/$n; ln -sfn $W/nets116/${n}_m01 $W/all116/${n}_m01; done; cd $W/code
NETS_C4=$W/all116 OUT=$W/res/C4.json $P score_exch.py $W/swap116=C4 | tee $W/res/C4.txt
echo; echo WITHOUT THE GLOBAL SIGNAL; NOGLOBAL=1 NETS_C4=$W/all116 OUT=$W/res/C4_ng.json $P score_exch.py $W/swap116=C4 | tee $W/res/C4_ng.txt
