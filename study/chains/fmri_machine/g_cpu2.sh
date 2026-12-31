#!/bin/bash
# part G on cpu2: UCL (trained on NeuroBOLT and ds003768 rest), then ds003768 sleep runs; each waits for memory and for the development run
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 10; done; }
B=/data/code/bgv18.sh; mkdir -p /data/out/g
until grep -q "^EXIT" /data/logs/h17_C3_tv.log; do sleep 10; done
need 24; HEART=/data/out/c/ZS_ucl $B g_ucl 1 cablea.py "ZS:nb+rest>ucl" /data/out/g/ucl 4 all all tv; echo UCL_DONE
need 40; HEART=/data/out/c/C3sleep $B g_sleep 1 cablea.py C3sleep /data/out/g/sleep 5 all all tv; echo SLEEP_DONE
echo G_CPU2_DONE
