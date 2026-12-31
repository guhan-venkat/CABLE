#!/bin/bash
# Part AA: SIREN on the scalp EEG at a quarter, once and four times its width. Learning rate on the 17 development people, then the three data sets without design people.
cd /data/y/codew; export NOLOCK=1; P="/data/env/bin/python -W ignore -u"; L=/data/logs; O=/data/out8; mkdir -p $O; ln -sfn /data/y/code/c4_folds.json c4.json; ln -sfn /data/y/code/c3_folds.json c3.json; ln -sfn /data/y/code/nat_folds.json nat.json
tune() { echo "{\"lr\": $2, \"width\": $1, \"arr\": \"/data/y/arr7\", \"folds\": [0, 1, 2], \"seeds\": [42]}" > $O/plan_w$1_$2.jsonl; $P nets_tune.py run siren $O/plan_w$1_$2.jsonl $O/tune_w$1 >> $L/aa_tune.log 2>&1; }
pick() { $P aa_pick.py $O/tune_w$1 $1 2>> $L/aa_pick.log; }
tune 0.25 0.0003; tune 0.25 0.001; read a e <<< "$(pick 0.25)"; [ "$e" = 1 ] && { tune 0.25 0.003; read a e <<< "$(pick 0.25)"; }
tune 4 0.0003; tune 4 0.0001; read b e <<< "$(pick 4)"; [ "$e" = 1 ] && { tune 4 0.00003; read b e <<< "$(pick 4)"; }
echo "picked w0.25 $a w4 $b $(date -u +%H:%M)" >> $L/aa.done
[ -n "$a" ] && [ -n "$b" ] || { echo "AA_STOPPED no rate" >> $L/aa.done; exit 1; }
for s in c4 c3 nat; do for w in 1 0.25 4; do
  r=0.0003; [ $w = 0.25 ] && r=$a; [ $w = 4 ] && r=$b
  $P nets.py --net siren --width $w --lr $r --seeds 42 --split $s.json --name "$s*" --arr /data/y/arr6v --targets '/data/y/t7/{place}/{scan}.npz' --out $O/w$w > $L/aa_${s}_w$w.log 2>&1; echo "$s w$w exit $? $(date -u +%H:%M)" >> $L/aa.done
  mkdir -p /shuttle5/res8/logs; cp -r $O/w* $O/tune_w* /shuttle5/res8/ 2>/dev/null; cp $L/aa* /shuttle5/res8/logs/
done; done; echo AA_DONE >> $L/aa.done; cp $L/aa.done /shuttle5/res8/logs/
