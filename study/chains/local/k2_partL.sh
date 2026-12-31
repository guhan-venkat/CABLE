#!/bin/bash
# Part L on the hub: ds000116 as a sixth left-out set (linear estimator and one-layer network), its inputs for the networks, then sites against people
export EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MODEL=/data/code/model14 SWAP=/data/code/swap LODO=/data/code/lodo; P=/data/env/bin/python; O=/data/lodo/run6; ALL=nb+rest+dg+ucl+nat+odd
need() { until [ $(free -g | awk 'NR==2 {print $7}') -ge $1 ]; do sleep 3; done; }
cp /data/code/k2/sites.py /data/code/lodo/; cp /data/code/k2/h3_export.py /data/newsites/code/; cd /data/code/lodo; need 6
$P -u lodo.py prep $O odd maps > /data/logs/L_prep.log 2>&1; echo "PREP $?"
mkdir -p /data/newsites/h3odd; (cd /data/newsites/code; SETS=$ALL ONLY=odd $P h3_export.py $O /data/newsites/h3odd > /data/logs/L_export.log 2>&1; echo "EXPORT $?")
need 10; $P -u lodo.py run $O 4 $ALL lodo maps:est,maps:mlp > /data/logs/L_lodo.log 2>&1; echo "LODO6 $?"
need 14; $P -u sites.py run $O 9 $ALL > /data/logs/L_sites.log 2>&1; echo "SITES $?"
echo PARTL_DONE
