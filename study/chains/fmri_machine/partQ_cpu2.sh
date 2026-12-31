#!/bin/bash
# Part Q, test: lags begin 6.4 s after the volume (AHEAD=8, chosen on the 17 development people), EEG alone, then with the heart
cd /data/code/model24; export EVIDENCE=/data/evidence4 FOLDS=/data/folds2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 AHEAD=8; O=/data/out/q/test; mkdir -p $O; P=/data/env/bin/python
run() { s=$1; k=$2; n=$3; $P -u cablea.py "$s" $O/$k $n all all tv > $O/$k.log 2>&1 && HEART=$O/$k $P -u cablea.py "$s" $O/${k}_h $n all all tv > $O/${k}_h.log 2>&1; echo "EXIT $? $k" >> $O/done; }
run "ZS:nb+rest>ucl" ucl 6; run C3 C3 13; run C1a C1a 13; echo ALL >> $O/done
