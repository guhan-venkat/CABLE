#!/bin/bash
# scores of S9 in the NeuroBOLT data and at UCL, and the arms of table 2's new-site columns
P=/data/env/bin/python; W=/home/ubuntu/w; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2; cd /data/code/model31
( EVIDENCE=/data/evidence $P score_final.py C1a $W/res/s9_C1a_all.json with=/data/out/f/C1a_gap without=$W/s9/C1a_gap fmri=/data/out/c/C1a_fmri_only > ~/logs/s9s_C1a_all.log 2>&1 ) &
( EVIDENCE=/data/evidence $P score_final.py C1a $W/res/s9_C1a_eeg.json with=/data/out/f/C1a_gap0 without=$W/s9/C1a_gap fmri=/data/out/c/C1a_fmri_only > ~/logs/s9s_C1a_eeg.log 2>&1 ) &
( EVIDENCE=$W/ev_ucl FOLDS=/data/folds2 $P score_final.py "ZS:nb+rest>ucl" $W/res/s9_ucl_all.json with=/sleep/out/f/ucl_gap without=$W/s9/ucl_gap fmri=/sleep/out/c/ucl_fmri_only > ~/logs/s9s_ucl_all.log 2>&1 ) &
( EVIDENCE=$W/ev_ucl FOLDS=/data/folds2 $P score_final.py "ZS:nb+rest>ucl" $W/res/s9_ucl_eeg.json with=/sleep/out/f/ucl_gap0 without=$W/s9/ucl_gap fmri=/sleep/out/c/ucl_fmri_only > ~/logs/s9s_ucl_eeg.log 2>&1 ) &
wait
echo S9SCORED > ~/logs/s9s.done
