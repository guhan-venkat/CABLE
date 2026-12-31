#!/bin/bash
# CABLE with a person own fMRI, fitted on training people alone, no heart, for the comparison with UnEBOLT fine-tuned on the same volumes
export EVID="[[0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032, 0.0064]]" KS="[1]"; F=/data/out/personal_to; mkdir -p $F
TASKS=first,other /data/code/bgv29.sh pers_C1a 1 fill.py C1a /data/out/c/C1a_to $F/C1a 9 all all to; echo C1A_DONE
EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 EEG2=/sleep/eeg2b TASKS=other /data/code/bgv29.sh pers_C3 1 fill.py C3 /sleep/out/c/C3_to $F/C3 9 all all to; echo C3_DONE
