#!/bin/bash
# matrices of every recording before whitening, power of the channels that are not scalp EEG, check against the stored features
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; P=/data/env/bin/python; cd /data/code/controls
$P -u eegs.py aux nb 10 > ~/logs/aux.log 2>&1
for s in nb rest odd ucl; do $P -u eegs.py cross $s 30 > ~/logs/cross_$s.log 2>&1; done
for s in nb rest odd ucl; do $P -u eegs.py check $s; done > ~/logs/check.log 2>&1
