#!/bin/bash
# after the cleaning of the resting scans: T3 energies with 24 s, the development picks for S3, S9 in three sets
while kill -0 6456 2>/dev/null; do sleep 4; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; P=/data/env/bin/python; W=/home/ubuntu/w
mkdir -p $W/morlet24
cd /data/code/fair30; WIN_S=24 $P -u morlet26.py /sleep/evidence4/bridge009/ds003768/eeg26 $W/morlet24/c3 10 > ~/logs/mor_c3.log 2>&1
WIN_S=24 $P -u morlet26.py /data/ev116/bridge009/ds000116/eeg26 $W/morlet24/c4 10 > ~/logs/mor_c4.log 2>&1
echo MORLET_DONE > ~/logs/mor.done
