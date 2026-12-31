#!/bin/bash
# arrays of the 57 rest runs for the raw-EEG networks, 8 at a time
export EVIDENCE=/data/evidence4 ARR=/shuttle/arr4 UNEREPO=/data/unerepo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; cd /data/unerepo; mkdir -p $ARR/c3
/data/env/bin/python -c "import json; print('\n'.join(json.load(open('/data/folds2/c3_folds.json'))['runs']))" | xargs -P 8 -n 4 /data/uneenv/bin/python /data/code/une14/une_prep.py c3
ls $ARR/c3/*.npz | wc -l; echo PREP_DONE
