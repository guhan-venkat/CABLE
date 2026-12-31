#!/bin/bash
# ds000116 with UnEBOLT: all comparisons again
export EVIDENCE=/data/ev116 FOLDS=/data/folds2 EEG2=/data/eeg116/final FMRI2=/data/fmri2 OMP_NUM_THREADS=8 SWAP=/data/code/swap; cd /data/code/model24; P=/data/env/bin/python; O=/data/out/res116; mkdir -p $O; N=/data/out/nets_pull/nets_c4
A="cable=cable:/data/out/c4/to mel2=fair:/data/out/c4/mel2:mel2_mlp mel2ridge=fair:/data/out/c4/mel2:mel2_ridge siren=net:$N/siren sparcnet=net:$N/sparcnet unebolt=une:/data/out/une_c4"
OUT=$O/new_people_ds000116.json $P versus.py C4 $A > $O/versus.txt 2>&1
$P noheart.py C4 $O/noheart_ds000116.json $A > $O/noheart.txt 2>&1
$P noglobal.py C4 $O/noglobal_ds000116.json $A > $O/noglobal.txt 2>&1
$P with_heart.py C4 $O/with_heart_ds000116.json /data/out/c4/alone_to $A > $O/with_heart.txt 2>&1; echo SCORED
