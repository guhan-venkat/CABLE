#!/bin/bash
# one ingredient out at a time on C1a, three processes; waits until memory is there
until [ $(free -g | awk 'NR==2 {print $7}') -ge 14 ]; do sleep 20; done
/data/code/bgs.sh ab_C1a 1 ablate.py C1a /data/out/swap/ab_C1a 3 base,noalign,bands5,nocov,nospec,lag16,lag8,rough,nodev,popscale all to
/data/code/bgs.sh ab_C1a_k 1 ablate.py C1a /data/out/swap/ab_C1a 2 k160 all to
echo AB_C1A_DONE
