#!/bin/bash
# the rest of the development gaps with the heart on ds003768 rest: after the locked UCL gaps and the sleep runs, 5 workers; finished parts are kept
until grep -q UCL_HEART_GAP_DONE /data/logs/g3_ucl.log && grep -q G_CPU2_DONE /data/logs/g_cpu2.log && [ $(free -g | awk "NR==2 {print \$7}") -ge 28 ]; do sleep 15; done
OFFLINE=1 TASKS=gap GAPS="[10, 20, 40]" /data/code/bgv17.sh h_C3_gap 1 fill.py C3 /data/out/h17/C3_tv /data/out/h17/C3_gap_off 5 all all tv; echo HEART_GAP_DONE
