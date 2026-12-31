#!/bin/bash
# the final model, 12 members, on ds003768 and UCL (NeuroBOLT runs on the hub)
export EVID="[[0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032, 0.0064]]" SHAMGAPS="[20]" KS="[1, 2, 3]"
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 7; done; }
B=/data/code/bgv24.sh; F=/data/out/f
need 24; TASKS=first $B f_ucl_known 1 fill.py "ZS:nb+rest>ucl" /data/out/g/ucl_g0 $F/ucl_known 6 all all tv; echo UCL_KNOWN_DONE
until grep -q EXIT /data/logs/f_C3_gap.log; do sleep 5; done; echo C3_WITH_DONE
need 28; OFFLINE=1 TASKS=gap,motion $B f_C3_gap0 1 fill.py C3 /data/out/c/C3_tv $F/C3_gap0 8 all all tv; echo C3_WITHOUT_DONE
need 28; TASKS=first,other $B f_C3_known 1 fill.py C3 /data/out/h17/C3_tv $F/C3_known 8 all all tv; echo C3_KNOWN_DONE
need 28; TASKS=first,other $B f_C3_known0 1 fill.py C3 /data/out/c/C3_tv $F/C3_known0 8 all all tv; echo C3_KNOWN0_DONE
need 36; TASKS=other,rest $B f_sleep_known 1 fill.py C3sleep /data/out/g/sleep $F/sleep_known 4 all m01,m02,m03,m04 tv; echo SLEEP_KNOWN_DONE
echo FINAL_CPU2_DONE
