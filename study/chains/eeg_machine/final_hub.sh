#!/bin/bash
# the final model on the 22 NeuroBOLT people, 12 members: gaps, movement gaps, known minutes and runs, with and without the heart
export EVID="[[0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032, 0.0064]]" SHAMGAPS="[20]" KS="[1]"
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 7; done; }
B=/data/code/bgv24.sh; F=/data/out/f; mkdir -p $F
until [ $(ls /data/out/c/C1a_a4/*.npz 2>/dev/null | wc -l) -ge 22 ]; do sleep 5; done
need 30; OFFLINE=1 TASKS=gap,motion $B f_C1a_gap 1 fill.py C1a /data/out/g/C1a $F/C1a_gap 9 all all tv; echo C1A_WITH_DONE
need 30; OFFLINE=1 TASKS=gap,motion $B f_C1a_gap0 1 fill.py C1a /data/out/c/C1a_tv $F/C1a_gap0 9 all all tv; echo C1A_WITHOUT_DONE
need 30; TASKS=first,other $B f_C1a_known 1 fill.py C1a /data/out/g/C1a $F/C1a_known 9 all all tv; echo C1A_KNOWN_DONE
need 30; TASKS=first,other $B f_C1a_known0 1 fill.py C1a /data/out/c/C1a_tv $F/C1a_known0 9 all all tv; echo C1A_KNOWN0_DONE
echo FINAL_HUB_DONE
