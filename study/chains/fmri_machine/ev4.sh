#!/bin/bash
# exploration: short calibrations with the rule that weighs settings by their errors in left-out stretches. First member.
export EVID="[[0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032, 0.0064], [0]]" SAVEGRID=1 VARIANTS="[[0.3, 0.002, 0]]" TASKS=first
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 5; done; }
D=$(for i in 01 02 03 04 05 06 08 09 10 12 13 14 15 17 19 20 22; do printf "loso_sub$i,"; done); D=${D%,}; B=/data/code/bgv22.sh
need 18; MINUTES="[1, 2, 3, 5]" $B ev4_C3 1 fill.py C3 /data/out/h17/C3_tv /data/out/i/ev4_C3 6 all m01 tv; echo EV4_C3_DONE
need 18; MINUTES="[2, 3, 5, 8, 11]" $B ev4_nb 1 fill.py C1a /data/out/i/pop_C1a_h100 /data/out/i/ev4_nb 6 $D m01 tv; echo EV4_NB_DONE
