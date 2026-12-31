#!/bin/bash
# part G3 on the hub: 20-volume gaps, offline, the five untouched NeuroBOLT people, without and with the heart
B=/data/code/bgv18.sh
OFFLINE=1 TASKS=gap GAPS="[20]" $B g3_held0 2 fill.py nb_held /data/out/c/held_tv /data/out/g/held_gap0 3 all all tv; echo HELD_GAP0_DONE
OFFLINE=1 TASKS=gap GAPS="[20]" $B g3_held 2 fill.py nb_held /data/out/g/held /data/out/g/held_gap 3 all all tv; echo HELD_GAP_DONE
