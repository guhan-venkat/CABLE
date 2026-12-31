#!/bin/bash
# next3.sh "WITH WEIGHTS" "SECOND SEED" "SPLITS": after the running queue: personal test, second training seed for the others and their personal test, then splits of the 20-split test
while ! grep -q QUEUE_DONE /data/logs/queue_nb.log; do sleep 20; done
bash /data/code/gpu/personal.sh 12345 nb $1
for n in $2; do bash /data/code/gpu/seedq.sh 2026 nb $n; bash /data/code/gpu/personal.sh 2026 nb $n; done
bash /data/code/gpu/queue.sh nb $3
