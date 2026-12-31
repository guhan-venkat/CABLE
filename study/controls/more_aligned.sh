#!/bin/bash
# more settings for the two networks on aligned voltage: the best learning rate of SIREN stood at the edge of the first search, and the stronger shrinkage helped at the reference settings
cd /data/code; export OMP_NUM_THREADS=2; P=/data/env/bin/python; F='"folds": [0, 1, 2], "seeds": [42]'
until grep -q TUNE_DONE /data/logs/tune_siren_eas.log 2>/dev/null; do sleep 5; done
mkdir -p /data/tuneA/more
printf '%s\n' "{\"arr\": \"/data/arr_eb\", \"input\": \"raw\", \"lr\": 0.00003, $F}" "{\"arr\": \"/data/arr_eb\", \"input\": \"raw\", \"lr\": 0.0001, \"wd\": 0.5, $F}" > /data/tuneA/x_eb.jsonl
printf '%s\n' "{\"arr\": \"/data/arr_ebs\", \"input\": \"raw\", \"lr\": 0.0001, $F}" "{\"arr\": \"/data/arr_ebs\", \"input\": \"raw\", \"lr\": 0.00003, $F}" > /data/tuneA/x_ebs.jsonl
printf '%s\n' "{\"arr\": \"/data/arr_ebs\", \"input\": \"raw\", \"lr\": 0.0003, $F}" "{\"arr\": \"/data/arr_ebs\", \"input\": \"raw\", \"wd\": 0.5, $F}" > /data/tuneA/y_ebs.jsonl
($P -W ignore nets_tune.py run siren /data/tuneA/x_ebs.jsonl /data/tuneA/more/ebs > /data/logs/more_siren_ebs.log 2>&1; $P -W ignore nets_tune.py run siren /data/tuneA/x_eb.jsonl /data/tuneA/more/eb > /data/logs/more_siren_eb.log 2>&1) &
$P -W ignore nets_tune.py run sparcnet /data/tuneA/y_ebs.jsonl /data/tuneA/more/ebs > /data/logs/more_sparcnet_ebs.log 2>&1 &
wait; echo MORE_DONE > /data/logs/more.done
