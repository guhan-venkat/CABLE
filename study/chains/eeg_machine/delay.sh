#!/bin/bash
# population prediction when the output may wait for a little more EEG (development people): 0, 1.6, 3.2, 6.4, 12 s
until grep -q EXIT /data/logs/f3_off.log; do sleep 5; done
for a in 2 4 8 15; do AHEAD=$a TASKS=none /data/code/bgv3.sh delay_$a 1 fill.py nb_dev17 /data/out/cablea/dev17c /data/out/fill3/delay_$a 9; done
