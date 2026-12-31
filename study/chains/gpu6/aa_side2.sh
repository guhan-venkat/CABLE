#!/bin/bash
# Part AA, second helper: the wide network on ds003768 at once, and the narrow one after width 1 has ended. The machine ends at 00:11 UTC, and only sets with all three widths are scored, so ds003768 comes before NATVIEW.
cd /data/y/codew; export NOLOCK=1; P="/data/env/bin/python -W ignore -u"; L=/data/logs; O=/data/out8
run() { $P nets.py --net siren --width $2 --lr $3 --seeds 42 --split $1.json --name "$1*" --arr /data/y/arr6v --targets '/data/y/t7/{place}/{scan}.npz' --out $O/w$2 > $L/aaside_$1_w$2.log 2>&1; echo "side2 $1 w$2 exit $? $(date -u +%H:%M)" >> $L/aa.done; mkdir -p /shuttle5/res8/logs; cp -r $O/w* /shuttle5/res8/ 2>/dev/null; cp $L/aa* /shuttle5/res8/logs/; }
run c3 4 0.00003 &
while pgrep -f "width 1 .*split c3.json" > /dev/null; do sleep 5; done; run c3 0.25 0.0003
wait
