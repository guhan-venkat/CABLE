#!/bin/bash
# ds000116: the files NeuroBOLT and UnEBOLT read, then the arrays for the raw-EEG networks
E=/data/evidence4/bridge009/ds000116; mkdir -p $E; [ -d $E/eeg26 ] || cp -r /shuttle/ev116/eeg26 $E/
cd /data/code/jne/build; export BRIDGE009=/data/code/bridge009
/data/nbenv/bin/python build.py net oddball /data/none /data/fmri2/oddball $E > /data/logs/net116.log 2>&1; tail -1 /data/logs/net116.log
export EVIDENCE=/data/evidence4 ARR=/data/arr116 UNEREPO=/data/unerepo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; cd /data/unerepo; mkdir -p $ARR/c4
/data/env/bin/python -c "import json; print('\n'.join(json.load(open('/data/folds2/c4_folds.json'))['runs']))" | xargs -P 8 -n 6 /data/uneenv/bin/python /data/code/une14/une_prep.py c4 > /data/logs/prep116.log 2>&1
ls $ARR/c4/*.npz | wc -l; echo NET116_DONE
