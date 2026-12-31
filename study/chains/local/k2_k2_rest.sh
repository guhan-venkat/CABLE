#!/bin/bash
# the rest of K2 on the hub, one step at a time so that memory is never shared by two of them: missing members of K2a, then K2c without and with the heart
export EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; P=/data/env/bin/python; O=/data/out/newsites
need() { until [ $(free -g | awk 'NR==2 {print $7}') -ge $1 ]; do sleep 5; done; }
echo "parts at the start"; $P /data/code/k2/parts.py $O/cable_k2a $O/cable_k2b
cd /data/newsites/model; rm -f $O/cable_k2a/odd.npz
need 20; $P -u cablea.py "ZS:nb>odd" $O/cable_k2a 3 all all to > /data/logs/k2_cablea3.log 2>&1; echo "K2A_FINAL $?"
cd /data/code/model24
need 26; $P -u cablea.py "ZS:nb+rest>odd" $O/cable_k2_tv 3 all all tv > /data/logs/k2_tv.log 2>&1; echo "K2_TV $?"
need 26; HEART=$O/cable_k2_tv $P -u cablea.py "ZS:nb+rest>odd" $O/cable_k2_htv 3 all all tv > /data/logs/k2_htv.log 2>&1; echo "K2C $?"
echo "parts at the end"; $P /data/code/k2/parts.py $O/cable_k2a $O/cable_k2b $O/cable_k2_tv $O/cable_k2_htv
echo K2_REST_DONE
