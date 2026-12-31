#!/bin/bash
# Part AC on the graphics card: SIREN on the scalp EEG, trained on targets without the signals of the body. Penn State first, then the oddball data; seed 42.
cd /data/y/code; export NOLOCK=1; P="/data/env/bin/python -W ignore -u"; L=/data/logs; O=/data/out9; mkdir -p $O ~/ac/t; tar -xzf ~/ac/tb.tgz -C ~/ac/t; md5sum nets.py; ls ~/ac/t/rest | head -2; ls /data/y/t7/rest | head -2
for s in c3 c4; do $P nets.py --net siren --seeds 42 --split /data/y/code/${s}_folds.json --name "$s*" --arr /data/y/arr6v --targets "$HOME/ac/t/{place}/{scan}.npz" --out $O > $L/ac_siren_$s.log 2>&1; echo "siren $s exit $? $(date -u +%H:%M)" >> $L/ac.done; mkdir -p /shuttle5/res9; cp -r $O/siren_s42 /shuttle5/res9/; done; echo AC_DONE >> $L/ac.done
