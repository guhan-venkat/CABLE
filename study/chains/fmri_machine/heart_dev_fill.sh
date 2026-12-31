#!/bin/bash
# development: gap filling on ds003768 rest with the heart as a second input, after its population model (wide grid) is there
until grep -q "^EXIT" /data/logs/h17_C3_tv.log && [ $(free -g | awk "NR==2 {print \$7}") -ge 16 ]; do sleep 10; done
OFFLINE=1 TASKS=gap GAPS="[10, 20, 40]" /data/code/bgv17.sh h_C3_gap 1 fill.py C3 /data/out/h17/C3_tv /data/out/h17/C3_gap_off 6 all all tv
echo HEART_GAP_DONE
