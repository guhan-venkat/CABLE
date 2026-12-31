#!/bin/bash
# Part AC on processors: residual targets, single linear model, Morlet cells; then the twelve members with constant weights
export NOLOCK=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 MODEL=/data/code/model31 SWAP=/data/code/swap BRIDGE009=/data/code/bridge009 FINE=1 G0=1; P="/data/env/bin/python -W ignore -u"; O=$HOME/ac; V=/sleep/keep_1230/v1; mkdir -p $O/log; cd /data/code/controls2
nb() { env EVIDENCE=/data/evidence MORLET=/data/bench/morlet "$@"; }; c3() { env EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 MORLET=/sleep/morlet4 EEG2=/sleep/eeg2b FMRI2=/sleep/fmri2 "$@"; }; c4() { env EVIDENCE=/data/ev116 FOLDS=/data/folds2 MORLET=/data/morlet116 EEG2=/data/eeg116/final FMRI2=/data/fmri2 "$@"; }
c3 $P bodyout.py targets C3 $O/t/rest /sleep/out/g/alone_C3_to $V/all_c3 > $O/log/t_C3.log 2>&1 &
c4 $P bodyout.py targets C4 $O/t/oddball /data/out/c4/alone_to $V/all_c4 > $O/log/t_C4.log 2>&1 &
nb $P bodyout.py targets C1a $O/t/nb /data/out/g/alone_C1a_to $V/all_nb > $O/log/t_C1a.log 2>&1 &
wait; tail -qn 1 $O/log/t_*.log; echo TARGETS_DONE >> $O/done
