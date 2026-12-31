#!/bin/bash
# means of the three trainings (runs that exist are skipped)     avg_nets.sh SPLITS NAMES MAPS ARR OUT PY
export NOLOCK=1 OMP_NUM_THREADS=4; cd ~/w/exch/code
for n in siren sparcnet; do o="--lr .0003 --wd 2 --drop .3"; [ $n = sparcnet ] && o="--lr .01 --wd .5 --drop 0"; $6 -W ignore cpu_nets.py nets.py --net $n --split $1 --name "$2" --input m01 --sizes cable --maps $3 --arr $4 --out $5 $o | tail -n 2; done
