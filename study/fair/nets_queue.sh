#!/bin/bash
# All runs of the two networks on one GPU machine. Finished runs are skipped, so after any stop start it again with the same words.
#   setsid nohup bash nets_queue.sh OUT 'nb|loso_*,nb|released,c3|*,c4|*' > /data/logs/nets_queue.log 2>&1 < /dev/null &
# Optional settings in front of the command: NETS="sparcnet siren"  SPLIT=splits.json or a fold file  SEEDS=42,2026,114514  INPUT=avg, raw, ea or m01
#   ARR=folder of the EEG arrays  TARGETS=folder of the corrected fMRI  MAPS=folder of CABLE's maps  PY=python  MORE="other options of nets.py"
# The two networks take turns on the GPU, one training at a time. Two or more machines can share a list by giving each its own NETS or SEEDS.
out=$1; names=$2; [ -n "$names" ] || { sed -n 2,6p "$0"; exit 1; }
cd "$(dirname "$(readlink -f "$0")")" && mkdir -p "$out/logs"
for net in ${NETS:-sparcnet siren}; do
  log="$out/logs/${net}_${INPUT:-avg}_$(date -u +%m%d_%H%M%S).log"
  for try in 1 2 3; do                    # a second and third try after a crash; the finished runs stay
    ${PY:-/data/env/bin/python} -W ignore nets.py --net $net --split "${SPLIT:-/data/code/gpu/splits.json}" --name "$names" --out "$out" --seeds "${SEEDS:-42,2026,114514}" \
      --input "${INPUT:-avg}" --arr "${ARR:-/data/arr}" --targets "${TARGETS:-}" --maps "${MAPS:-/data/maps}" ${MORE:-} >> "$log" 2>&1 && break
    echo "$(date -u +%H:%M) $net stopped with an error, try $try, see $log"; sleep 20
  done && echo "$(date -u +%H:%M) $net finished" &
done; wait; echo "$(date -u +%H:%M) NETS_QUEUE_DONE"
