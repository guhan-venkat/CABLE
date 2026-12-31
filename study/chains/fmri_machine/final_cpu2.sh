#!/bin/bash
# the final model (heart weights of the population, personal step learned from the known volumes), all 12 members: gaps, movement gaps, known minutes and runs
export EVID="[[0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032, 0.0064]]" SHAMGAPS="[20]" KS="[1, 2, 3]"
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 7; done; }
B=/data/code/bgv24.sh; F=/data/out/f
until grep -q FIN_NB_DONE /data/logs/fin1.log; do sleep 5; done
need 24; OFFLINE=1 TASKS=gap,motion $B f_ucl_gap 1 fill.py "ZS:nb+rest>ucl" /data/out/g/ucl_g0 $F/ucl_gap 6 all all tv; echo UCL_WITH_DONE
need 24; OFFLINE=1 TASKS=gap,motion $B f_ucl_gap0 1 fill.py "ZS:nb+rest>ucl" /data/out/c/ZS_ucl_g0 $F/ucl_gap0 6 all all tv; echo UCL_WITHOUT_DONE
need 28; OFFLINE=1 TASKS=gap,motion $B f_C3_gap 1 fill.py C3 /data/out/h17/C3_tv $F/C3_gap 7 all all tv; echo C3_WITH_DONE
need 28; OFFLINE=1 TASKS=gap,motion $B f_C1a_gap 1 fill.py C1a $F/pop_C1a $F/C1a_gap 7 all all tv; echo C1A_WITH_DONE
need 28; OFFLINE=1 TASKS=gap,motion $B f_C3_gap0 1 fill.py C3 /data/out/c/C3_tv $F/C3_gap0 7 all all tv; echo C3_WITHOUT_DONE
need 28; OFFLINE=1 TASKS=gap,motion $B f_C1a_gap0 1 fill.py C1a $F/pop_C1a0 $F/C1a_gap0 7 all all tv; echo C1A_WITHOUT_DONE
need 28; TASKS=first,other $B f_C3_known 1 fill.py C3 /data/out/h17/C3_tv $F/C3_known 7 all all tv; echo C3_KNOWN_DONE
need 28; TASKS=first,other $B f_C1a_known 1 fill.py C1a $F/pop_C1a $F/C1a_known 7 all all tv; echo C1A_KNOWN_DONE
need 24; TASKS=first $B f_ucl_known 1 fill.py "ZS:nb+rest>ucl" /data/out/g/ucl_g0 $F/ucl_known 6 all all tv; echo UCL_KNOWN_DONE
echo FINAL_CPU2_DONE
