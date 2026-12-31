#!/bin/bash
# S5 (EMG, EOG, wire loops) and S2 (alignment) in the NeuroBOLT data
cd /data/code/controls; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 EVIDENCE=/data/evidence CHUNKS=4; P=/data/env/bin/python
$P -u arms.py C1a ~/w/arms/C1a 15 mono,diff,loops,own16,level,raw,fixed all to > ~/logs/arms_C1a.log 2>&1
$P -u arms.py C1a ~/w/arms/C1a 15 popw all to > ~/logs/arms_C1a_popw.log 2>&1
