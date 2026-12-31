#!/bin/bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MODEL=/data/code/model31 SWAP=/data/code/swap BRIDGE009=/data/code/bridge009; P="/data/env/bin/python -W ignore"; O=$HOME/still; K=/data/keep_1230; mkdir -p $O; cd /data/code/controls2
EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 FMRI2=/sleep/fmri2 $P still.py C3 $O/c3.json cable=cable:/sleep/out/c/C3_to one=nostate:$K/arms/C3/own siren=net:/sleep/out/nets_pull/nets_c3/siren mel=fair:/sleep/out/c/C3_mel2_train:mel2_mlp > $O/c3.txt 2>&1 &
EVIDENCE=/data/ev116 FOLDS=/data/folds2 FMRI2=/data/fmri2 $P still.py C4 $O/c4.json cable=cable:/data/out/c4/to one=nostate:$K/arms/C4/own siren=net:/data/out/nets_pull/nets_c4/siren mel=fair:/data/out/c4/mel2:mel2_mlp > $O/c4.txt 2>&1 &
EVIDENCE=/sleep/natm/small FOLDS=/sleep/natm/folds NATNAMES=/sleep/natm/names.json FMRI2=/data/out/keep/nat/nat $P still.py C3 $O/nat.json one=nostate:$HOME/lam/nat siren=net:/data/out/keep/late/gpu2/nets_nat/siren > $O/nat.txt 2>&1 &
wait; tail -qn 4 $O/c3.txt $O/c4.txt $O/nat.txt | cut -c1-200
