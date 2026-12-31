#!/bin/bash
# exploration on development people: whole stretches of the own fMRI known (first minutes, one other run), evidence-weighted, past only, first member
export TASKS=first,other KS="[1]" EVID="[[0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032, 0.0064], [0, 0.00002, 0.0002]]" SAVEGRID=1 VARIANTS="[[0.3, 0.002, 0]]"
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 10; done; }
D=$(for i in 01 02 03 04 05 06 08 09 10 12 13 14 15 17 19 20 22; do printf "loso_sub$i,"; done); D=${D%,}
until grep -q EV_C3N_DONE /data/logs/evid.log; do sleep 5; done
need 18; MINUTES="[1, 2, 3, 5]" /data/code/bgv19.sh evcal_C3 1 fill.py C3 /data/out/h17/C3_tv /data/out/i/evcal_C3 5 all m01 tv; echo EVCAL_C3_DONE
need 18; MINUTES="[3, 5, 8, 11]" /data/code/bgv19.sh evcal_nb 1 fill.py C1a /data/out/i/pop_C1a_h100 /data/out/i/evcal_nb 5 $D m01 tv; echo EVCAL_NB_DONE
