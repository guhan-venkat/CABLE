#!/bin/bash
# personal step and gap filling on the 22 people of C1a, then the fills from the surrounding fMRI alone
B=/data/code/bgv14.sh; O=/data/out/c; export EVIDENCE=/data/evidence FOLDS=/data/code/bridge009/results
TASKS=first,other,gap,gapother,sparse,motion,motionx $B c_C1a_past 1 fill.py C1a $O/C1a_tv $O/C1a_past 10
$B c_C1a_fmri_only 1 fmri_only.py C1a $O/C1a_fmri_only 10
OFFLINE=1 TASKS=first,other,gap,gapother,sparse,motion,motionx $B c_C1a_off 1 fill.py C1a $O/C1a_tv $O/C1a_off 10
AHEAD=4 $B c_C1a_a4 1 cablea.py C1a $O/C1a_a4 12 all all tv
AHEAD=4 TASKS=first,other,gap $B c_C1a_wait 1 fill.py C1a $O/C1a_a4 $O/C1a_wait 10
echo C1A_FILL_DONE
