#!/bin/bash
# ds003768: one ingredient of the first member removed at a time, three workers
/data/code/bgs.sh ab_C3 1 ablate.py C3 /data/out/swap/ab_C3 3 base,noalign,bands5,nocov,nospec,lag16,lag8,rough,nodev,popscale all to; echo AB_C3_DONE
