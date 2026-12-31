#!/bin/bash
# swap test on ds003768 rest: grid of inputs and readouts, then one ingredient out at a time
/data/code/bgs.sh sw_C3 1 swap.py C3 /data/out/swap/C3 4 all all
echo GRID_DONE
/data/code/bgs.sh ab_C3 1 ablate.py C3 /data/out/swap/ab_C3 4 base,noalign,bands5,nocov,nospec,lag16,lag8,rough,nodev,popscale all to
/data/code/bgs.sh ab_C3_k 1 ablate.py C3 /data/out/swap/ab_C3 3 k160 all to
echo SWAP_C3_DONE
