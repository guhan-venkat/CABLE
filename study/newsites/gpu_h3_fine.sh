#!/bin/bash
# the check of nets_fine.py: same splits, inputs and seeds as gpu_h3.sh, other output folder
cd /data/newsites/code
for d in nb rest dg ucl nat; do for net in sparcnet siren; do
  /data/env/bin/python -u -W ignore nets_fine.py --net $net --split /data/newsites/splits/h3_$d.json --name 'h3|*' --input m01 --maps /data/newsites/h3/maps/$d --arr /data/newsites/h3/arr --out /data/newsites/nets_h3_fine --epochs 600 --patience 30 \
    > /data/newsites/nets_h3_fine/logs/${d}_$net.log 2>&1 && echo "$d $net finished" || echo "$d $net FAILED"
done; done
echo NS_FINE_DONE
