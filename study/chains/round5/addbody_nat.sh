#!/bin/bash
# the model of all body signals for NATVIEW once more (its predictions were on another volume), then the EEG on top of it
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MODEL=/data/code/model31 SWAP=/data/code/swap BRIDGE009=/data/code/bridge009 FINE=1 MINVOL=150 EVIDENCE=/sleep/natm/small FOLDS=/sleep/natm/folds NATNAMES=/sleep/natm/names.json BODY=/data/out/keep/nat/nat/body FMRI2=/data/out/keep/nat/nat; P="/data/env/bin/python -W ignore -u"; O=$HOME/ab; cd /data/code/controls2
time $P bodymodels.py C3 $O/all_nat ${1:-3} to > $O/all_nat.log 2>&1; tail -n 2 $O/all_nat.log | cut -c1-300; ls $O/all_nat | wc -l
