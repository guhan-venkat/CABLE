#!/bin/bash
until [ $(free -g | awk "NR==2 {print \$7}") -ge 22 ]; do sleep 10; done
TARGETS=65 HEART=/data/out/c/held65_tv /data/code/bgv18.sh g_held65 2 cablea.py nb_held /data/out/g/held65 4 all all tv; echo HELD65_HEART_DONE
