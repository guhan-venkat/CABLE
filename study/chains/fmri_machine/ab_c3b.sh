#!/bin/bash
# one ingredient out at a time on ds003768, after the heart run and the own-data test, when memory is there
until grep -q "^EXIT" /data/logs/h_C3_tv.log && grep -q "^EXIT" /data/logs/c_C3sleep_own.log && [ $(free -g | awk "NR==2 {print \$7}") -ge 22 ]; do sleep 20; done
/data/code/bgs.sh ab_C3 1 ablate.py C3 /data/out/swap/ab_C3 3 base,noalign,bands5,nocov,nospec,lag16,lag8,rough,nodev,popscale all to
/data/code/bgs.sh ab_C3_k 1 ablate.py C3 /data/out/swap/ab_C3 2 k160 all to
echo AB_C3_DONE
