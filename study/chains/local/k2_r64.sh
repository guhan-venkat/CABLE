#!/bin/bash
# 64 regions and the global signal, CABLE for everyone in ds003768 (rest) and NeuroBOLT; first make room: the features of the cleaning before the final one (same runs as in evidence4)
rm -rf /data/evidence3/bridge009/ds003768 /data/evidence3/bridge009/sleep; df -h /data | tail -1
export EVIDENCE=/data/evidence4 FOLDS=/data/folds2 FMRI2=/data/fmri2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; P=/data/env/bin/python; cd /data/code/model25; ls /data/folds2
$P regions64.py targets; echo "TARGETS $?"
export TARGETS=65
$P -u cablea.py C3 /data/out/c/C3_65 12 all all to > /data/logs/r64_C3.log 2>&1; echo "C3_65 $?"
$P -u cablea.py C1a /data/out/c/C1a_65 12 all all to > /data/logs/r64_C1a.log 2>&1; echo "C1a_65 $?"
echo R64_DONE
