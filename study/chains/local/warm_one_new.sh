#!/bin/bash
# the single linear model (first of the twelve, g = 0: key nostate) at the two new sites, trained on the NeuroBOLT training people only, and with ds003768 added
cd /data/code/model24; export EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2; P=/data/env/bin/python; O=/data/out/newsites
$P -u cablea.py "ZS:nb>ucl" $O/one_h1 1 all m01 to > /data/logs/one_h1.log 2>&1
$P -u cablea.py "ZS:nb+rest>ucl" $O/one_h2 1 all m01 to > /data/logs/one_h2.log 2>&1
export EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 EEG2=/data/eeg116/final
$P -u cablea.py "ZS:nb>odd" $O/one_k2a 1 all m01 to > /data/logs/one_k2a.log 2>&1
$P -u cablea.py "ZS:nb+rest>odd" $O/one_k2b 1 all m01 to > /data/logs/one_k2b.log 2>&1
echo ONE_NEW_DONE >> /data/logs/one_k2b.log
