#!/bin/bash
# ds003768, second chain: the secondary runs of the locked Part C, one after another, once the first chain (c3_chain.sh) has ended
B=/data/code/bgv14.sh; F=/data/code/bgf.sh; O=/data/out/c; export EVIDENCE=/data/evidence4 FOLDS=/data/folds2 MORLET=/data/morlet4
until grep -q CHAIN1_DONE /data/logs/c3_chain.log; do sleep 30; done
TASKS=first,gap,gapother,sparse,motion,motionx $B c_C3_past 1 fill.py C3 $O/C3_tv $O/C3_past 14
OFFLINE=1 TASKS=gapother,sparse,motion,motionx $B c_C3_off2 1 fill.py C3 $O/C3_tv $O/C3_off2 14
AHEAD=4 $B c_C3_a4 1 cablea.py C3 $O/C3_a4 14 all all tv
GSR=1 $B c_C3_gsr 1 cablea.py C3 $O/C3_gsr 14 all all tv
SCALE=runz $F c_C3_mel2r 1 corrected.py C3 $O/C3_mel2_runz 14 mel2_mlp,mel2_ridge v26
$B c_C3all 1 cablea.py C3all $O/C3all 14 all all tv
echo CHAIN2_DONE
