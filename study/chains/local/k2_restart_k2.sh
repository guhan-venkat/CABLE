#!/bin/bash
# after two workers were killed for lack of memory: stop my own hanging K2 runs by id, show what is complete, then finish them one after the other
echo "before:"; for d in cable_k2a cable_k2b cable_k2_tv cable_k2_htv; do echo "$d $(ls /data/out/newsites/$d/parts 2>/dev/null | wc -l) parts"; done
kill 218565 223925 222525 2>/dev/null; sleep 1
for p in 223914 223935; do for c in $(ps -o pid= --ppid $p); do kill $c 2>/dev/null; done; kill $p 2>/dev/null; done; sleep 3
ps -eo pid,args | grep "cablea.py\|cable_k2.sh\|wait_a.sh\|again_a2.sh" | grep -v grep | cut -c1-140
free -g | sed -n 2p
