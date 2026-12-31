#!/bin/bash
# queue.sh SET NAME... : UnEBOLT, 65 outputs, one split after another; finished splits are skipped
set_=$1; shift; mkdir -p /data/out/une/$set_ /data/logs /data/splits; cd /data/code/gpu
for n in "$@"; do
  o=/data/out/une/$set_/$n.npz; [ -f $o ] && continue
  python3 -c "import json,sys; json.dump(json.load(open('/data/code/gpu/splits.json'))['$set_|$n'], open('/data/splits/${set_}_$n.json','w'))"
  /data/une/bin/python une_run.py $set_ $n /data/splits/${set_}_$n.json $o 65 12345 20 > /data/logs/une_${set_}_$n.log 2>&1
  echo "$(date -u +%H:%M) $n exit $?" >> /data/logs/queue_$set_.log
done; echo "QUEUE_DONE $set_" >> /data/logs/queue_$set_.log
