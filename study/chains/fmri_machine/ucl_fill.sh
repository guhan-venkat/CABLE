#!/bin/bash
# UCL: gaps (offline) and own minutes with the g = 0 picks, no UCL person in training; then the fills from the fMRI alone
B=/data/code/bgv14.sh; O=/data/out/c; S="ZS:nb+rest>ucl"
OFFLINE=1 TASKS=gap,motion GAPS="[5, 10, 20, 40, 80]" $B c_ucl_gap 1 fill.py "$S" $O/ZS_ucl_g0 $O/ucl_gap_off 4 all all tv
MINUTES="[1, 2, 3, 5]" TASKS=first $B c_ucl_first 1 fill.py "$S" $O/ZS_ucl_g0 $O/ucl_first 4 all all tv
$B c_ucl_fmri_only 1 fmri_only.py "$S" $O/ucl_fmri_only 4
echo UCL_FILL_DONE
