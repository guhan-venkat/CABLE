#!/bin/bash
# checks of the final personal step on development people, first member
G="[[0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032, 0.0064]]"
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 5; done; }
D=$(for i in 01 02 03 04 05 06 08 09 10 12 13 14 15 17 19 20 22; do printf "loso_sub$i,"; done); D=${D%,}; B=/data/code/bgv23.sh
# 1: without EVID the new code must give what the locked code gave
need 10; OFFLINE=1 TASKS=gap,first,other GAPS="[20]" MINUTES="[3]" KS="[1]" /data/code/bgv18.sh fin_reg18 2 fill.py C3 /data/out/h17/C3_tv /data/out/i/reg18 1 c3_00 m01 tv
OFFLINE=1 TASKS=gap,first,other GAPS="[20]" MINUTES="[3]" KS="[1]" $B fin_reg23 2 fill.py C3 /data/out/h17/C3_tv /data/out/i/reg23 1 c3_00 m01 tv; echo REG_DONE
# 2: the final rule against the rule table
need 18; EVID=$G OFFLINE=1 TASKS=gap GAPS="[20]" $B fin_C3 1 fill.py C3 /data/out/h17/C3_tv /data/out/i/fin_C3 5 all m01 tv; echo FIN_C3_DONE
need 18; EVID=$G OFFLINE=1 TASKS=gap GAPS="[20]" $B fin_nb 1 fill.py C1a /data/out/i/pop_C1a_h100 /data/out/i/fin_nb 5 $D m01 tv; echo FIN_NB_DONE
