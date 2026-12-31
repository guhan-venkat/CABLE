#!/bin/bash
# gpu2: after the running fold of ds000116, the two networks on the EEG of NATVIEW, then UnEBOLT's folds given as arguments
P=$1; shift; while [ -d /proc/$P ]; do sleep 3; done
cd /data/code/fair; SPLIT=/data/natm/folds/splits.json ARR=/data/arrN bash nets_queue.sh /data/out/nets_nat "nat|*" > /data/logs/nets_nat.log 2>&1
echo "$(date -u +%H:%M) NETS_NAT exit $?" >> /data/logs/queue_nat.log
bash /data/code/natview/gpu_nat.sh 0 "$@"
