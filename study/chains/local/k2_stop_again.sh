#!/bin/bash
# stops my own rerun again_a.sh and its workers, to free memory
A=$(ps -eo pid,args | awk '$3 == "/data/code/k2/again_a.sh" {print $1}'); M=$(ps -eo pid,args | awk '/cablea.py ZS:nb>odd \/data\/out\/newsites\/cable_k2a 3/ && !/awk/ {print $1}')
for m in $M; do W="$W $(ps -o pid= --ppid $m)"; done; kill $A $M $W; sleep 3; free -g | sed -n 2p; ps -eo pid,rss,etimes,args --sort=-rss | head -18 | cut -c1-120; sudo dmesg | grep -i "killed process" | tail -2 | cut -c1-120
