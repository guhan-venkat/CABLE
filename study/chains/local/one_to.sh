#!/bin/bash
# correction: the single linear model at the two new sites with `to` (the first run used the unpatched cablea.py, where ZS ignores `to`, and so had the validation people in training)
cd /data/code/model26z; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 G0=1; P=/data/env/bin/python; O=/data/out/newsites/one_to; mkdir -p $O
export EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds
$P -u cablea.py "ZS:nb>ucl" $O/one_h1 1 all m01 to > $O/one_h1.log 2>&1
$P -u cablea.py "ZS:nb+rest>ucl" $O/one_h2 1 all m01 to > $O/one_h2.log 2>&1
export EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 EEG2=/data/eeg116/final
$P -u cablea.py "ZS:nb>odd" $O/one_k2a 1 all m01 to > $O/one_k2a.log 2>&1
$P -u cablea.py "ZS:nb+rest>odd" $O/one_k2b 1 all m01 to > $O/one_k2b.log 2>&1
echo ONE_TO_DONE > $O/done
