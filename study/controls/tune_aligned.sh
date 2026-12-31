#!/bin/bash
# S11a on the GPU machine: SIREN and SPaRCNet on aligned voltage, own search on the 17 development people (folds 0-2, one seed). One folder per kind of alignment
cd /data/code; export OMP_NUM_THREADS=2; P=/data/env/bin/python; A="0, 1, 2"
for k in "one .001 ea" "one .1 eas" "bands .001 eb" "bands .1 ebs"; do set -- $k; $P -u align_arr.py /data/arr/nb /data/arr_$3/nb $1 $2 8 > /data/logs/align_$3.log 2>&1; done
mkdir -p /data/tuneA
for net in siren sparcnet; do
  lr=$([ $net = siren ] && echo "0.0001" || echo "0.0003")
  echo "{\"input\": \"avg\", \"folds\": [$A], \"seeds\": [42]}" > /data/tuneA/ref_$net.jsonl
  printf '%s\n' "{\"input\": \"raw\", \"folds\": [$A], \"seeds\": [42]}" "{\"input\": \"raw\", \"scale\": \"raw\", \"folds\": [$A], \"seeds\": [42]}" "{\"input\": \"raw\", \"lr\": $lr, \"folds\": [$A], \"seeds\": [42]}" "{\"input\": \"raw\", \"wd\": 0.5, \"folds\": [$A], \"seeds\": [42]}" > /data/tuneA/four_$net.jsonl
  head -n 2 /data/tuneA/four_$net.jsonl > /data/tuneA/two_$net.jsonl
done
one() { net=$1; $P -W ignore nets_tune.py run $net /data/tuneA/ref_$net.jsonl /data/tuneA/avg > /data/logs/tune_${net}_avg.log 2>&1
  for k in "eb four" "ea four" "ebs two" "eas two"; do set -- $k; sed "s#{#{\"arr\": \"/data/arr_$1\", #" /data/tuneA/$2_$net.jsonl > /data/tuneA/$1_$net.jsonl; $P -W ignore nets_tune.py run $net /data/tuneA/$1_$net.jsonl /data/tuneA/$1 > /data/logs/tune_${net}_$1.log 2>&1; done; echo TUNED >> /data/logs/tune_${net}.done; }
one siren & one sparcnet & wait; echo TUNE_ALIGNED_DONE > /data/logs/tuneA.done
