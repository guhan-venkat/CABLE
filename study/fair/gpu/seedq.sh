#!/bin/bash
# seedq.sh SEED SET NAME... : UnEBOLT, 65 outputs, another training seed; own output folder; finished splits are skipped. Weights of the chosen epoch: /data/out/une_ck
seed=$1; set_=$2; shift 2; mkdir -p /data/out/une_s$seed/$set_ /data/logs /data/splits; cd /data/code/gpu
for n in "$@"; do
  o=/data/out/une_s$seed/$set_/$n.npz; [ -f $o ] && continue
  python3 -c "import json; json.dump(json.load(open('/data/code/gpu/splits.json'))['$set_|$n'], open('/data/splits/${set_}_$n.json','w'))"
  /data/une/bin/python une_run.py $set_ $n /data/splits/${set_}_$n.json $o 65 $seed 20 > /data/logs/une_s${seed}_${set_}_$n.log 2>&1
  echo "$(date -u +%H:%M) $n seed $seed exit $?" >> /data/logs/queue_s${seed}_$set_.log
done
