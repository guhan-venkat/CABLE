#!/bin/bash
# ds003768, third chain: after the locked heart tests, one step at a time, 8 workers at most
need() { until [ $(free -g | awk 'NR==2 {print $7}') -ge $1 ]; do sleep 10; done; }
B=/data/code/bgv14.sh; F=/data/code/bgf.sh; O=/data/out/c; export EVIDENCE=/data/evidence4 FOLDS=/data/folds2 MORLET=/data/morlet4
until grep -q G_CPU2_DONE /data/logs/g_cpu2.log; do sleep 10; done
need 34; TASKS=gap,gapother,sparse,motion,motionx $B c_C3_past 1 fill.py C3 $O/C3_tv $O/C3_past 8; echo PAST_DONE
need 34; OFFLINE=1 TASKS=gapother,sparse,motion,motionx $B c_C3_off2 1 fill.py C3 $O/C3_tv $O/C3_off2 8; echo OFF2_DONE
need 30; AHEAD=4 $B c_C3_a4 1 cablea.py C3 $O/C3_a4 9 all all tv; echo A4_DONE
need 30; GSR=1 $B c_C3_gsr 1 cablea.py C3 $O/C3_gsr 9 all all tv; echo GSR_DONE
need 24; SCALE=runz $F c_C3_mel2r 1 corrected.py C3 $O/C3_mel2_runz 8 mel2_mlp,mel2_ridge v26; echo MEL2R_DONE
need 44; $B c_C3all 1 cablea.py C3all $O/C3all 5 all all tv
echo CHAIN3_DONE
