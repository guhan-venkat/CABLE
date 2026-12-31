#!/bin/bash
# H3 on the GPU machine: SIREN and SPaRCNet on CABLE's component scores, one maps folder per left-out set, ON_MAPS settings of nets.py, three seeds
#   setsid nohup bash gpu_h3.sh > /data/logs/ns_h3.log 2>&1 < /dev/null &
until grep -q NS_H1H2_DONE /data/logs/ns_h1h2.log; do sleep 5; done
R=/data/newsites; H=$R/h3; mkdir -p $R/nets_h3/logs; cd $R/code
for d in nb rest dg ucl nat; do
  for net in sparcnet siren; do
    /data/env/bin/python -W ignore nets.py --net $net --split $R/splits/h3_$d.json --name 'h3|*' --input m01 --maps $H/maps/$d --arr $H/arr --out $R/nets_h3 > $R/nets_h3/logs/${d}_$net.log 2>&1 && echo "$d $net finished"
  done
done; echo NS_H3_DONE
