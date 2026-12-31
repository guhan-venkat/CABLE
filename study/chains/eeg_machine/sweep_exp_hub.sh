#!/bin/bash
/data/code/bgs.sh sw_exp1 2 sweep_export.py maps nb_dev17 /data/sweep/arr 6
/data/code/bgs.sh sw_exp2 2 sweep_export.py maps C1a /data/sweep/arr 6
/data/code/bgs.sh sw_exp3 4 sweep_export.py morlet nb /data/sweep/arr
/data/code/bgs.sh sw_exp4 16 sweep_export.py lodo /data/lodo/run /data/sweep/arr nb rest dg ucl nat
SETS=nb+rest+dg+ucl+nat+odd /data/code/bgs.sh sw_exp5 16 sweep_export.py lodo /data/lodo/run6 /data/sweep/arr odd
