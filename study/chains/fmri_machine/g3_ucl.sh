#!/bin/bash
# part G3 on UCL: gaps, offline, with the heart (constant weights)
until [ $(free -g | awk "NR==2 {print \$7}") -ge 22 ]; do sleep 10; done
OFFLINE=1 TASKS=gap GAPS="[5, 10, 20, 40, 80]" /data/code/bgv18.sh g_ucl_gap 1 fill.py "ZS:nb+rest>ucl" /data/out/g/ucl_g0 /data/out/g/ucl_gap 4 all all tv; echo UCL_HEART_GAP_DONE
