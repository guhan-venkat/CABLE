#!/bin/bash
# S9 at UCL, with the evidence folder that holds the UCL recordings
until grep -q S9W_DONE ~/logs/s9w.done; do sleep 3; done
cd /data/code/model31; P=/data/env/bin/python; O=/home/ubuntu/w/s9; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 EVID="[[0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032, 0.0064]]" SHAMGAPS="[]" FOLDS=/data/folds2 EVIDENCE=/home/ubuntu/w/ev_ucl
NOEEG=1 HEART=$O/ucl_pop0 $P -u cablea.py "ZS:nb+rest>ucl" $O/ucl_pop 5 all m01 tv > ~/logs/s9_ucl_pop.log 2>&1
NOEEG=1 OFFLINE=1 TASKS=gap,motion $P -u fill.py "ZS:nb+rest>ucl" $O/ucl_pop $O/ucl_gap 5 all m01 tv > ~/logs/s9_ucl_gap.log 2>&1
echo S9U_DONE > ~/logs/s9u.done
