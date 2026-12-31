#!/bin/bash
# CABLE fitted on the training people only (`to`): H1 (NeuroBOLT -> UCL) and H2 (NeuroBOLT + ds003768 rest -> UCL). 12 members, all settings; H1 and H2 read the "nostate" (g = 0) predictions
#   setsid nohup bash run_cable.sh PROCS GB_FREE > /data/logs/ns_cable.log 2>&1 < /dev/null &        starts a test when GB_FREE gigabytes are available
cd /data/newsites/model; if [ -d /data/evidence4 ]; then export EVIDENCE=/data/evidence4 FOLDS=/data/folds2; else export EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; O=/data/newsites/cable; P=/data/env/bin/python; need() { until [ $(free -g | awk 'NR==2 {print $7}') -ge $1 ]; do sleep 10; done; }
[ "$3" = check ] && { need $2; $P -u cablea.py "ZS:nb+rest>ucl" $O/check_tv $1 all m01,m05,m09 tv; exit; }      # the copy with tv against the stored run /data/out/c/ZS_ucl (cpu2)
need $2; $P -u cablea.py "ZS:nb>ucl" $O/h1 $1 all all to
need $2; $P -u cablea.py "ZS:nb+rest>ucl" $O/h2 $1 all all to
echo NS_CABLE_DONE
