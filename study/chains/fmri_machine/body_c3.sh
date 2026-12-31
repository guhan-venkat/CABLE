#!/bin/bash
# what a prediction from heart, movement and drowsiness alone reaches on ds003768 rest, and what CABLE knows beyond it
export EEG2=/data/eeg2b FMRI2=/data/fmri2; B=/data/code/bgv14.sh; O=/data/out/c
$B c_C3_base 1 baselines.py C3 $O/C3_base 3 all tv
$B c_C3_beyond 2 beyond.py C3 $O/C3_tv $O/C3_base
echo BODY_C3_DONE
