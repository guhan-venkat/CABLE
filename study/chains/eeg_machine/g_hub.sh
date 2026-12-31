#!/bin/bash
# part G on the hub: the five untouched NeuroBOLT people, then NATVIEW (first member, 8 folds of people), without and with the heart
B=/data/code/bgv18.sh; mkdir -p /data/out/g
( HEART=/data/out/c/held_tv $B g_held 1 cablea.py nb_held /data/out/g/held 6 all all tv; echo HELD_DONE ) &
export EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds
$B g_nat0 2 cablea.py CV8:nat /data/out/g/nat0 1 all m01 tv
HEART=/data/out/g/nat0 $B g_nat 2 cablea.py CV8:nat /data/out/g/nat 1 all m01 tv
echo NAT_DONE; wait; echo G_HUB_DONE
