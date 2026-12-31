#!/bin/bash
# raw spectra and covariances of the development, Penn State and oddball recordings, at low priority beside the CABLE fits
export WORK=$HOME/w OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MODEL=/data/code/model31; mkdir -p $HOME/z/log $WORK; cd $HOME/z
for s in nb rest odd; do nice -n 10 /data/env/bin/python -W ignore -u eegs.py cross $s 3 > log/cross_$s.log 2>&1; done; echo CROSS_DONE >> log/done
