#!/bin/bash
# exploration on development people: how far the heart weights may move from person to person inside the gap filling (third number of VARIANTS). First member only.
export OFFLINE=1 TASKS=gap GAPS="[10, 20, 40]" VARIANTS="[[0.3, 0.002], [0.3, 0.002, 0.3], [0.3, 0.002, 0.1], [0.3, 0.002, 0.03], [0.3, 0.002, 0.01], [0.3, 0.002, 0]]"
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 10; done; }
D=$(for i in 01 02 03 04 05 06 08 09 10 12 13 14 15 17 19 20 22; do printf "loso_sub$i,"; done); D=${D%,}
need 20; /data/code/bgv19.sh i_nb 1 fill.py C1a /data/out/i/pop_C1a_h100 /data/out/i/gap_nb 4 $D m01 tv; echo DELTA_NB_DONE
need 20; /data/code/bgv19.sh i_C3 1 fill.py C3 /data/out/h17/C3_tv /data/out/i/gap_C3 4 all m01 tv; echo DELTA_C3_DONE
