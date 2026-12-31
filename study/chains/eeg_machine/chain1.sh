#!/bin/bash
# after the causal rerun: registered recipe on the second dataset (4 at a time), then both models on ds006040
while ! grep -q EXIT /data/logs/ca_dev2.log; do sleep 5; done
/data/code/bg.sh reg_c3 4 ../bridge009/b9rev2.py ext 5 v26_
cp /data/code/cable2/cablea_next.py /data/code/cable2/cablea.py
/data/code/bg.sh ca_dg 2 cablea.py dgdev /data/out/cablea/dgdev 6
/data/code/bg.sh reg_dg 4 registered_dg.py /data/out/registered_dg 4
