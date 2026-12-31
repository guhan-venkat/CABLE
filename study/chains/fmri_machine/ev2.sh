#!/bin/bash
# exploration on development people: the evidence decides how personal the EEG weights are; the heart keeps the weights of the population. First member.
export EVID="[[0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032, 0.0064], [0]]" SAVEGRID=1 VARIANTS="[[0.3, 0.002, 0]]" KS="[1]" GAPS="[10, 20, 40]"
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 5; done; }
D=$(for i in 01 02 03 04 05 06 08 09 10 12 13 14 15 17 19 20 22; do printf "loso_sub$i,"; done); D=${D%,}; B=/data/code/bgv20.sh
until grep -q EVCAL_NB_DONE /data/logs/evcal.log; do sleep 5; done
need 18; OFFLINE=1 TASKS=gap $B ev2_C3 1 fill.py C3 /data/out/h17/C3_tv /data/out/i/ev2_C3 5 all m01 tv; echo EV2_C3_DONE
need 18; OFFLINE=1 TASKS=gap $B ev2_nb 1 fill.py C1a /data/out/i/pop_C1a_h100 /data/out/i/ev2_nb 5 $D m01 tv; echo EV2_NB_DONE
need 18; TASKS=first,other MINUTES="[1, 2, 3, 5]" $B ev2cal_C3 1 fill.py C3 /data/out/h17/C3_tv /data/out/i/ev2cal_C3 5 all m01 tv; echo EV2CAL_C3_DONE
need 18; TASKS=first,other MINUTES="[3, 5, 8, 11]" $B ev2cal_nb 1 fill.py C1a /data/out/i/pop_C1a_h100 /data/out/i/ev2cal_nb 5 $D m01 tv; echo EV2CAL_NB_DONE
need 18; OFFLINE=1 TASKS=gap VARIANTS="[[0.3, 0.002]]" $B ev2_nbn 1 fill.py C1a /data/out/i/pop_C1a_h0 /data/out/i/ev2_nbn 5 $D m01 tv; echo EV2_NBN_DONE
