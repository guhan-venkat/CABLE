#!/bin/bash
# ds003768, second chain, every step waits for the memory it needs (GB available)
need() { until [ $(free -g | awk 'NR==2 {print $7}') -ge $1 ]; do sleep 10; done; }
B=/data/code/bgv14.sh; F=/data/code/bgf.sh; O=/data/out/c; export EVIDENCE=/data/evidence4 FOLDS=/data/folds2 MORLET=/data/morlet4
until grep -q "^EXIT" /data/logs/c_C3_reg.log; do sleep 10; done; echo REG_DONE
need 36; KS="[1, 2, 3]" TASKS=other,rest $B c_C3sleep_own 1 fill.py C3sleep $O/C3sleep $O/C3sleep_own 5; echo OWN_DONE
need 30; TASKS=first $B c_C3_first 1 fill.py C3 $O/C3_tv $O/C3_first 12; echo FIRST_DONE
need 36; TASKS=gap,gapother,sparse,motion,motionx $B c_C3_past 1 fill.py C3 $O/C3_tv $O/C3_past 12
need 36; OFFLINE=1 TASKS=gapother,sparse,motion,motionx $B c_C3_off2 1 fill.py C3 $O/C3_tv $O/C3_off2 12
need 30; AHEAD=4 $B c_C3_a4 1 cablea.py C3 $O/C3_a4 14 all all tv
need 30; GSR=1 $B c_C3_gsr 1 cablea.py C3 $O/C3_gsr 14 all all tv
need 20; SCALE=runz $F c_C3_mel2r 1 corrected.py C3 $O/C3_mel2_runz 14 mel2_mlp,mel2_ridge v26
need 44; $B c_C3all 1 cablea.py C3all $O/C3all 6 all all tv
echo CHAIN2_DONE
