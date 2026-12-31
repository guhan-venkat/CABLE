#!/bin/bash
# SIREN and SPaRCNet on the EEG for H1 and H2, settings of the fair test (nets.py unchanged, its own SETTINGS), three seeds
#   setsid nohup bash gpu_h1h2.sh > /data/logs/ns_h1h2.log 2>&1 < /dev/null &
R=/data/newsites; ln -sfn /data/arr/nb $R/arr/nb; ln -sfn /data/arr4/c3 $R/arr/c3; mkdir -p $R/nets/logs; cd $R/code
for net in sparcnet siren; do
  /data/env/bin/python -W ignore nets.py --net $net --split $R/splits/nets.json --name 'new|h1,new|h2' --out $R/nets --arr $R/arr > $R/nets/logs/h1h2_$net.log 2>&1 && echo "$net finished" &
done; wait; echo NS_H1H2_DONE
