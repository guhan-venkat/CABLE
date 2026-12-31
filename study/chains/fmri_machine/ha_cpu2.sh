#!/bin/bash
# the heart alone on ds003768 rest and UCL; then the UCL gaps with the heart (version with constant weights, as fixed for open eyes)
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 10; done; }
B=/data/code/bgv18.sh
need 14; $B ha_ucl 2 heart_alone.py "ZS:nb+rest>ucl" /data/out/g/alone_ucl 1; echo HA_UCL_DONE
need 14; $B ha_C3 1 heart_alone.py C3 /data/out/g/alone_C3 4; echo HA_C3_DONE
need 14; $B ha_C3r 1 heart_alone.py C3 /data/out/g/alone_C3_rate 4 tv rate; echo HA_C3R_DONE
echo HA_CPU2_DONE
