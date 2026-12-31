#!/bin/bash
# the model with the heart for the tables: all 22 NeuroBOLT people left out in turn, 64 regions on the released split, gaps
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 10; done; }
B=/data/code/bgv18.sh
need 30; HEART=/data/out/c/C1a_tv $B g_C1a 1 cablea.py C1a /data/out/g/C1a 6 all all tv; echo C1A_HEART_DONE
need 24; TARGETS=65 HEART=/data/out/c/held65_tv $B g_held65 2 cablea.py nb_held /data/out/g/held65 4 all all tv; echo HELD65_HEART_DONE
need 30; OFFLINE=1 TASKS=gap GAPS="[5, 10, 20, 40, 80]" $B g_C1a_gap 1 fill.py C1a /data/out/g/C1a /data/out/g/C1a_gap 6 all all tv; echo C1A_HEART_GAP_DONE
