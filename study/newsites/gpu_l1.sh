#!/bin/bash
# Part L1: SIREN and SPaRCNet on CABLE's maps, trained on five sets, tested on ds000116 (the sixth); settings and seeds of H3
R=/data/newsites; H=$R/h3odd; mkdir -p $R/nets_l1/logs; cd $R/code
for net in sparcnet siren; do
  /data/env/bin/python -W ignore nets.py --net $net --split $H/h3_odd.json --name 'h3|*' --input m01 --maps $H/maps/odd --arr $H/arr --out $R/nets_l1 > $R/nets_l1/logs/odd_$net.log 2>&1 && echo "odd $net finished" &
done; wait; echo L1_NETS_DONE
