#!/bin/bash
# Part AC, third step: the twelve members with constant weights on the targets without the body, after the fits of step two; oddball first, then Penn State
export NOLOCK=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MODEL=/data/code/model31 SWAP=/data/code/swap BRIDGE009=/data/code/bridge009 FINE=1 G0=1; P="/data/env/bin/python -W ignore -u"; O=$HOME/ac; cd /data/code/controls2
c3() { env EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 EEG2=/sleep/eeg2b FMRI2=/sleep/fmri2 "$@"; }; c4() { env EVIDENCE=/data/ev116 FOLDS=/data/folds2 EEG2=/data/eeg116/final FMRI2=/data/fmri2 "$@"; }
while ! grep -q FITS_DONE $O/done; do sleep 3; done
c4 env BODYOUT=$O/t/oddball $P bodyout.py cable C4 $O/t/oddball $O/cable/C4 4 > $O/log/cable_C4.log 2>&1; echo "cable C4 exit $? $(date -u +%H:%M)" >> $O/done
c3 env BODYOUT=$O/t/rest $P bodyout.py cable C3 $O/t/rest $O/cable/C3 4 > $O/log/cable_C3.log 2>&1; echo "cable C3 exit $? $(date -u +%H:%M)" >> $O/done
