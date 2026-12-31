#!/bin/bash
# Part AC, second step: development targets, then the fits
export NOLOCK=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 MODEL=/data/code/model31 SWAP=/data/code/swap BRIDGE009=/data/code/bridge009 FINE=1 G0=1; P="/data/env/bin/python -W ignore -u"; O=$HOME/ac; V=/sleep/keep_1230/v1; mkdir -p $O/log; cd /data/code/controls2
nb() { env EVIDENCE=/data/evidence MORLET=/data/bench/morlet "$@"; }; c3() { env EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 MORLET=/sleep/morlet4 EEG2=/sleep/eeg2b FMRI2=/sleep/fmri2 "$@"; }; c4() { env EVIDENCE=/data/ev116 FOLDS=/data/folds2 MORLET=/data/morlet116 EEG2=/data/eeg116/final FMRI2=/data/fmri2 "$@"; }
[ -e ~/w/aux ] || { mkdir -p ~/w; ln -s /data/keep_1230/aux ~/w/aux; }
nb env N_EMG=8 $P bodyout.py targets C1a $O/t/nb /data/out/g/alone_C1a_to $V/all_nb > $O/log/t_C1a.log 2>&1; tail -n 1 $O/log/t_C1a.log; echo "targets nb $? $(date -u +%H:%M)" >> $O/done
one() { local s=$1 set=$2 t=$3; $s env BODYOUT=$O/t/$t $P bodyout.py linear $set $O/t/$t $O/linear/$set 3 > $O/log/linear_$set.log 2>&1; echo "linear $set exit $? $(date -u +%H:%M)" >> $O/done; $s env BODYOUT=$O/t/$t $P bodyout.py morlet $set $O/t/$t $O/grid/$set 4 > $O/log/morlet_$set.log 2>&1; echo "morlet $set exit $? $(date -u +%H:%M)" >> $O/done; }
one c4 C4 oddball; one c3 C3 rest; one nb C1a nb; echo FITS_DONE >> $O/done
