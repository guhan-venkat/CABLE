#!/bin/bash
# gpu_nat.sh WAIT_PID FOLD...     NATVIEW (Part M): folds of UnEBOLT once the program WAIT_PID has ended (0 = now). Same code, seed and settings as on the other sets
P=$1; shift; [ $P = 0 ] || while [ -d /proc/$P ]; do sleep 3; done
mkdir -p /data/out/une/nat /data/logs; cd /data/code/gpu
for n in "$@"; do
  o=/data/out/une/nat/$n.npz; [ -f $o ] && continue
  /data/une/bin/python une_run.py nat $n /data/natm/folds/split_$n.json $o 65 12345 20 > /data/logs/une_nat_$n.log 2>&1
  echo "$(date -u +%H:%M) $n exit $?" >> /data/logs/queue_nat.log
done; echo "QUEUE_DONE nat" >> /data/logs/queue_nat.log
