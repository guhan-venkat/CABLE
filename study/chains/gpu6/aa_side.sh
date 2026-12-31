#!/bin/bash
# Part AA beside the main chain (aa_gpu6.sh): the two smaller widths of ds003768 and NATVIEW, so that only the wide network is left for the chain. Finished folds are skipped there.
cd /data/y/codew; export NOLOCK=1; P="/data/env/bin/python -W ignore -u"; L=/data/logs; O=/data/out8
for s in c3 nat; do for w in 1 0.25; do
  r=0.0003; $P nets.py --net siren --width $w --lr $r --seeds 42 --split $s.json --name "$s*" --arr /data/y/arr6v --targets '/data/y/t7/{place}/{scan}.npz' --out $O/w$w > $L/aaside_${s}_w$w.log 2>&1; echo "side $s w$w exit $? $(date -u +%H:%M)" >> $L/aa.done
  mkdir -p /shuttle5/res8/logs; cp -r $O/w* /shuttle5/res8/ 2>/dev/null; cp $L/aa* /shuttle5/res8/logs/
done; done
