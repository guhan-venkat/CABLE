#!/bin/bash
# first look at the size of the prior: n0 a b
cd /data/code/model24; export EVIDENCE=/data/evidence OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PROCS=17 GLOBAL=1; P=/data/env/bin/python; W=/data/code/warm/warmdev.py
r() { $P $W $1 $2 $3 $4 $5 $6 >> /data/logs/warm_grid1.log 2>&1; }
( r g75 75 0 0; r g75_25 75 25 1000; r g75_75 75 75 1000; r g75_225 75 225 1000; r g75_675 75 675 1000 ) &
( r g0_75 0 75 1000; r g25_75 25 75 1000; r g225_75 225 75 1000; r g675_75 675 75 1000; r g225_225 225 225 1000 ) & wait; echo GRID_DONE >> /data/logs/warm_grid1.log
