#!/bin/bash
# Part C on ds003768, in this order. Logs in /data/logs/c_*.log
B=/data/code/bgv14.sh; F=/data/code/bgf.sh; O=/data/out/c; export EVIDENCE=/data/evidence4 FOLDS=/data/folds2 MORLET=/data/morlet4
$B c_C3_to 1 cablea.py C3 $O/C3_to 14 all all to
$B c_C3_tv 1 cablea.py C3 $O/C3_tv 14 all all tv
SCALE=train $F c_C3_mel2 1 corrected.py C3 $O/C3_mel2_train 14 mel2_mlp,mel2_ridge v26
$B c_C3sleep 1 cablea.py C3sleep $O/C3sleep 14 all all tv
TASKS=other $B c_C3_other 1 fill.py C3 $O/C3_tv $O/C3_other 14
OFFLINE=1 TASKS=gap $B c_C3_gap_off 1 fill.py C3 $O/C3_tv $O/C3_gap_off 14
$B c_C3_fmri_only 1 fmri_only.py C3 $O/C3_fmri_only 14
echo CHAIN1_DONE
