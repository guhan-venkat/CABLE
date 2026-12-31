#!/bin/bash
cd /data/code/alert3; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CACHE_REST=/sleep/evidence4/bridge009/ds003768/cache3 FMRI_REST=/sleep/fmri2/rest CACHE_SLEEP=/sleep/evidence4/bridge009/sleep/cache3 FMRI_SLEEP=/sleep/fmri2/sleep; P="/data/env/bin/python -u"; O=/data/out/coupling; mkdir -p $O
$P predicted_coupling.py rest /sleep/out/c/C3_tv $O/rest.json; echo rest $?
$P predicted_coupling.py sleep /sleep/out/c/C3sleep $O/sleep.json; echo sleep $?
$P predicted_coupling.py nb /data/out/c/C1a_tv $O/nb.json; echo nb $?
echo COUPLING_DONE
