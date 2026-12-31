#!/bin/bash
# one ingredient out at a time on C1a: finished parts are skipped, "rough" is the one that is missing (its worker was killed for lack of memory at 14:13); then 160 components
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 10; done; }
need 16; /data/code/bgs.sh ab_C1a 1 ablate.py C1a /data/out/swap/ab_C1a 2 base,noalign,bands5,nocov,nospec,lag16,lag8,rough,nodev,popscale all to; echo AB_C1A_DONE
need 16; /data/code/bgs.sh ab_C1a_k 1 ablate.py C1a /data/out/swap/ab_C1a 2 k160 all to; echo AB_C1A_K_DONE
