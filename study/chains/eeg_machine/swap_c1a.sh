#!/bin/bash
# swap test on C1a: grid of inputs and readouts, then one ingredient out at a time
/data/code/bgs.sh sw_C1a 1 swap.py C1a /data/out/swap/C1a 6 all all
/data/code/bgs.sh ab_C1a 1 ablate.py C1a /data/out/swap/ab_C1a 6 base,noalign,bands5,nocov,nospec,lag16,lag8,rough,nodev,popscale all to
/data/code/bgs.sh ab_C1a_k 1 ablate.py C1a /data/out/swap/ab_C1a 6 k160 all to
echo SWAP_C1A_DONE
