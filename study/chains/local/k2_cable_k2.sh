#!/bin/bash
# K2 on the hub: CABLE and the MEL models of H1 and H2 applied to ds000116 (reference FCz); then K2c, CABLE with the heart
E=/data/ev_k2/bridge009; if [ ! -d $E ]; then mkdir -p $E/heart; for f in /data/lodo/ev/bridge009/*; do b=$(basename $f); [ $b = heart ] || ln -s $(readlink -f $f) $E/$b; done; ln -s /data/ev116/bridge009/ds000116_fcz $E/ds000116; for s in nb rest ucl; do ln -s /data/lodo/ev/bridge009/heart/$s $E/heart/$s; done; ln -s /data/ev116/bridge009/heart/odd $E/heart/odd; fi
M=/data/morlet_k2; [ -d $M ] || { mkdir -p $M; for s in nb c3 ucl; do ln -s /data/newsites/morlet/$s $M/$s; done; ln -s /data/morlet116f/c4 $M/c4; }
export EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; P=/data/env/bin/python; O=/data/out/newsites
need() { until [ $(free -g | awk 'NR==2 {print $7}') -ge $1 ]; do sleep 4; done; }
until [ $(ls /data/morlet116f/c4 | wc -l) = 102 ] && ! ls /data/morlet116f/c4/*.part > /dev/null 2>&1; do sleep 3; done
(cd /data/newsites/code; NEW=odd MORLET=$M OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 $P mel_new.py /data/newsites/splits $O/mel_k2 > /data/logs/k2_mel.log 2>&1; echo "MEL_K2 $?") &
cd /data/newsites/model
need 22; $P -u cablea.py "ZS:nb>odd" $O/cable_k2a 5 all all to > /data/logs/k2_cablea.log 2>&1; echo "K2A $?"
need 26; $P -u cablea.py "ZS:nb+rest>odd" $O/cable_k2b 4 all all to > /data/logs/k2_cableb.log 2>&1; echo "K2B $?"
cd /data/code/model24
need 26; $P -u cablea.py "ZS:nb+rest>odd" $O/cable_k2_tv 4 all all tv > /data/logs/k2_tv.log 2>&1; echo "K2_TV $?"
need 26; HEART=$O/cable_k2_tv $P -u cablea.py "ZS:nb+rest>odd" $O/cable_k2_htv 4 all all tv > /data/logs/k2_htv.log 2>&1; echo "K2C $?"
wait; echo K2_HUB_DONE
