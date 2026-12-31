#!/bin/bash
cd /data/natg/code/model24; export EVIDENCE=/data/natg/ev FOLDS=/data/natg/folds OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 AHEAD=8; O=/data/out/q/test; mkdir -p $O; P=/data/env/bin/python
$P -u cablea.py CV8:nat $O/nat 5 all m01 tv > $O/nat.log 2>&1 && HEART=$O/nat $P -u cablea.py CV8:nat $O/nat_h 5 all m01 tv > $O/nat_h.log 2>&1; echo "EXIT $? nat" >> $O/done
