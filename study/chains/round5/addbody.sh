#!/bin/bash
# What the EEG adds to a model of all recorded signals of the body: the two predictions combined with two weights per signal, fitted on the other participants (model/with_heart.py, with the body model in place of the heart)
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2; P="/data/env/bin/python -W ignore"; V=/sleep/keep_1230/v1; O=$HOME/ab; K=/data/keep_1230; mkdir -p $O; cd /data/code/model31
EVIDENCE=/data/evidence $P with_heart.py C1a $O/nb.json $V/all_nb cable=cable:/data/out/c/C1a_to one=nostate:$K/arms/C1a/own siren=net:/data/out/nets_pull/nets_test/siren mel2=fair:/data/out/c/C1a_mel2:mel2_mlp > $O/nb.txt 2>&1 &
EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 $P with_heart.py C3 $O/c3.json $V/all_c3 cable=cable:/sleep/out/c/C3_to one=nostate:$K/arms/C3/own siren=net:/sleep/out/nets_pull/nets_c3/siren mel2=fair:/sleep/out/c/C3_mel2_train:mel2_mlp > $O/c3.txt 2>&1 &
EVIDENCE=/data/ev116 FOLDS=/data/folds2 $P with_heart.py C4 $O/c4.json $V/all_c4 cable=cable:/data/out/c4/to one=nostate:$K/arms/C4/own siren=net:/data/out/nets_pull/nets_c4/siren mel2=fair:/data/out/c4/mel2:mel2_mlp > $O/c4.txt 2>&1 &
wait; for s in nb c3 c4; do echo "== $s"; cut -c1-260 $O/$s.txt | tail -6; done
