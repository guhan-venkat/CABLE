#!/bin/bash
# the heart alone on NeuroBOLT and NATVIEW
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 10; done; }
B=/data/code/bgv18.sh
need 16; $B ha_C1a 1 heart_alone.py C1a /data/out/g/alone_C1a 3; echo HA_C1A_DONE
need 16; EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds $B ha_nat 1 heart_alone.py CV8:nat /data/out/g/alone_nat 2; echo HA_NAT_DONE
need 16; $B ha_C1a_rate 1 heart_alone.py C1a /data/out/g/alone_C1a_rate 3 tv rate; echo HA_HUB_DONE
