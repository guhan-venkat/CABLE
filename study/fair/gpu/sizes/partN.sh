#!/bin/bash
# Part N after the tuning: the old inputs with their old settings on the same folds, the choice, then the swap test and the left-out sets
until grep -q TUNE_DONE /data/logs/tuneN_siren.log; do sleep 3; done
export NOLOCK=1; cd /data/code/fairN; P="/data/env/bin/python -W ignore"; F='"folds":[0,1,2,3,4,5],"seeds":[42]'
echo "{\"input\":\"m01\",\"lr\":0.01,\"wd\":0.5,\"drop\":0.0,$F}" > unit_sparcnet.jsonl; echo "{\"input\":\"m01\",\"lr\":0.0003,\"wd\":2.0,\"drop\":0.3,$F}" > unit_siren.jsonl
for n in sparcnet siren; do $P nets_tune.py run $n unit_$n.jsonl /data/out/tuneN_unit > /data/logs/tuneN_unit_$n.log 2>&1; done
$P choose.py > /data/logs/partN_choice.log 2>&1 || { echo CHOICE_FAILED; exit 1; }
cat /data/logs/partN_choice.log; echo CHOICE_DONE
O=/data/out/nets_sizes; mkdir -p $O/logs; W=/data/newsites
for n in sparcnet siren; do opt="$(cat choice_$n.txt)"
  $P nets.py --net $n --split /data/code/gpu/splits.json --name 'nb|loso_*' --input m01 --maps /data/maps --out $O/swap $opt > $O/logs/swap_nb_$n.log 2>&1; echo "swap nb $n $?"
  $P nets.py --net $n --split /data/code/gpu/splits.json --name 'c3|*' --input m01 --maps /data/maps4 --arr /data/arr4 --out $O/swap $opt > $O/logs/swap_c3_$n.log 2>&1; echo "swap c3 $n $?"
  for d in nb rest dg ucl nat; do $P nets.py --net $n --split $W/splits/h3_$d.json --name 'h3|*' --input m01 --maps $W/h3/maps/$d --arr $W/h3/arr --out $O/h3 $opt > $O/logs/h3_${d}_$n.log 2>&1; echo "h3 $d $n $?"; done
  $P nets.py --net $n --split $W/h3odd/h3_odd.json --name 'h3|*' --input m01 --maps $W/h3odd/maps/odd --arr $W/h3odd/arr --out $O/h3 $opt > $O/logs/h3_odd_$n.log 2>&1; echo "h3 odd $n $?"
done; echo PARTN_DONE
