#!/bin/bash
# ds003768, second chain, memory-safe order: C3all holds the sleep runs too (about 7 GB per process), so 6 at a time
B=/data/code/bgv14.sh; F=/data/code/bgf.sh; O=/data/out/c; export EVIDENCE=/data/evidence4 FOLDS=/data/folds2 MORLET=/data/morlet4
until grep -q CHAIN1_DONE /data/logs/c3_chain.log; do sleep 15; done
$F c_C3_reg 1 corrected.py C3 $O/C3_reg 4 cable_like,cable,zeroshot v26
echo REG_DONE
KS="[1, 2, 3]" TASKS=other,rest $B c_C3sleep_own 1 fill.py C3sleep $O/C3sleep $O/C3sleep_own 5
echo OWN_DONE
TASKS=first $B c_C3_first 1 fill.py C3 $O/C3_tv $O/C3_first 12
echo FIRST_DONE
TASKS=gap,gapother,sparse,motion,motionx $B c_C3_past 1 fill.py C3 $O/C3_tv $O/C3_past 12
OFFLINE=1 TASKS=gapother,sparse,motion,motionx $B c_C3_off2 1 fill.py C3 $O/C3_tv $O/C3_off2 12
AHEAD=4 $B c_C3_a4 1 cablea.py C3 $O/C3_a4 14 all all tv
GSR=1 $B c_C3_gsr 1 cablea.py C3 $O/C3_gsr 14 all all tv
SCALE=runz $F c_C3_mel2r 1 corrected.py C3 $O/C3_mel2_runz 14 mel2_mlp,mel2_ridge v26
$B c_C3all 1 cablea.py C3all $O/C3all 6 all all tv
echo CHAIN2_DONE
