#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRIDGE009=/data/code/bridge009
cd /data/code/jne/build
/data/env/bin/python -u build.py oddball /data/eeg116/final/oddball /data/fmri2/oddball /data/ev116/bridge009/ds000116 14 > /data/logs/b116.log 2>&1 &
/data/env/bin/python -u build.py oddball /data/eeg116/final/oddball /data/fmri2/oddball /data/ev116/bridge009/ds000116_fcz 14 FCz > /data/logs/b116f.log 2>&1 &
wait; echo B116_DONE
