#!/bin/bash
# scores of Part U, NATVIEW
export EVIDENCE=/data/natm/ev FOLDS=/data/natm/folds MODEL=/data/natg/code/model24 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
W=/home/ubuntu/w/exch; P="$W/env/bin/python -W ignore"; mkdir -p $W/res $W/all; O=/data/natm/nets8
for n in siren sparcnet; do ln -sfn $O/$n $W/all/$n; ln -sfn $W/nets/${n}_m01 $W/all/${n}_m01; done; cd $W/code
NETS_C3=$W/all OUT=$W/res/NAT.json $P score_exch.py $W/swapout=C3 | tee $W/res/NAT.txt
echo; echo WITHOUT THE GLOBAL SIGNAL; NOGLOBAL=1 NETS_C3=$W/all OUT=$W/res/NAT_ng.json $P score_exch.py $W/swapout=C3 | tee $W/res/NAT_ng.txt
