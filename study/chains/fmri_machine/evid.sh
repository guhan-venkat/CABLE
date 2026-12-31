#!/bin/bash
# exploration on development people: the evidence of the known volumes decides how personal the weights are. First member, gaps, offline.
export OFFLINE=1 TASKS=gap GAPS="[10, 20, 40]" VARIANTS="[[0.3, 0.002, 0]]" EVID="[[0, 0.0002, 0.0006, 0.002, 0.006, 0.02], [0, 0.00002, 0.0002, 0.002]]" SAVEGRID=1
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 10; done; }
D=$(for i in 01 02 03 04 05 06 08 09 10 12 13 14 15 17 19 20 22; do printf "loso_sub$i,"; done); D=${D%,}
need 20; /data/code/bgv19.sh ev_nb 1 fill.py C1a /data/out/i/pop_C1a_h100 /data/out/i/ev_nb 5 $D m01 tv; echo EV_NB_DONE
need 20; /data/code/bgv19.sh ev_C3 1 fill.py C3 /data/out/h17/C3_tv /data/out/i/ev_C3 5 all m01 tv; echo EV_C3_DONE
export VARIANTS="[[0.3, 0.002]]"
need 20; /data/code/bgv19.sh ev_C3n 1 fill.py C3 /data/out/c/C3_tv /data/out/i/ev_C3n 5 all m01 tv; echo EV_C3N_DONE
