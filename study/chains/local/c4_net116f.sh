#!/bin/bash
# ds000116 with reference FCz: network files, arrays and Morlet energies, for models that come from other sets (K2)
E=/data/evidence4/bridge009; [ -d /data/evF ] || { mkdir -p /data/evF/bridge009; ln -sfn $E/ds000116_fcz /data/evF/bridge009/ds000116; }
rm -rf $E/ds000116/nbfmt $E/ds000116/eeg26                                             # made this evening from the hub's files; arrays and energies of this version exist
cd /data/code/jne/build; export BRIDGE009=/data/code/bridge009
/data/nbenv/bin/python build.py net oddball /data/c4names /data/fmri2/oddball $E/ds000116_fcz > /data/logs/net116f.log 2>&1; tail -1 /data/logs/net116f.log
export EVIDENCE=/data/evF ARR=/data/arr116f UNEREPO=/data/unerepo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; cd /data/unerepo; mkdir -p $ARR/c4
/data/uneenv/bin/python /data/code/une14/une_prep.py c4 sub01-scan01 > /data/logs/prep116f.log 2>&1                      # one alone first: it makes the links that the others share
/data/env/bin/python -c "import json; print('\n'.join(json.load(open('/data/folds2/c4_folds.json'))['runs'][1:]))" | xargs -P 8 -n 6 /data/uneenv/bin/python /data/code/une14/une_prep.py c4 >> /data/logs/prep116f.log 2>&1
ls $ARR/c4/*.npz | wc -l; export FOLDS=/data/folds2 MORLET=/data/morlet116f; mkdir -p $MORLET; /data/code/bgf.sh k_morletf 1 simple.py cache /data/folds2/splits.json "c4|*"; tail -n 1 /data/logs/k_morletf.log; ls $MORLET/c4 | wc -l; echo NET116F_DONE
