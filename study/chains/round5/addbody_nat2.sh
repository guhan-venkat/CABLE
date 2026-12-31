#!/bin/bash
# after the body model of NATVIEW: the EEG (single linear model with constant weights, SIREN) on top of it, and the same for the other sets with the single linear model
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2; P="/data/env/bin/python -W ignore"; O=$HOME/ab; cd /data/code/model31
EVIDENCE=/sleep/natm/small FOLDS=/sleep/natm/folds $P with_heart.py C3 $O/nat.json $O/all_nat one=nostate:$HOME/lam/nat ${1:-} > $O/nat.txt 2>&1; tail -n 5 $O/nat.txt | cut -c1-300
