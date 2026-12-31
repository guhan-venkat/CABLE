#!/bin/bash
# personal.sh SEED SET NAME... : trained UnEBOLT splits, fine-tuned on the test person's own data; finished ones are skipped
seed=$1; set_=$2; shift 2; mkdir -p /data/out/une_personal_s$seed/$set_; cd /data/code/gpu
for n in "$@"; do
  o=/data/out/une_personal_s$seed/$set_/$n.npz; [ -f $o ] && continue; w=/data/out/une_ck/${set_}_${n}_65_$seed.pt; [ -f $w ] || { echo "no weights $n" >> /data/logs/personal_$set_.log; continue; }
  /data/une/bin/python une_personal.py $set_ $n /data/splits/${set_}_$n.json $w $o > /data/logs/pers_s${seed}_${set_}_$n.log 2>&1
  echo "$(date -u +%H:%M) $n seed $seed exit $?" >> /data/logs/personal_$set_.log
done
