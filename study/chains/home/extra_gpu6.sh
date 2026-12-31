#!/bin/bash
# the last job of the SIREN chain, started now beside the others; the chain finds its files and skips them
cd /data/y/code; export NOLOCK=1; P="/data/env/bin/python -W ignore"
$P nets6.py --net siren --split nat_folds.json --name 'nat*' --arr /data/y/arr6v --out /data/out6 > /data/logs/six_siren_nat_early.log 2>&1; echo "siren nat (early) exit $? $(date -u +%H:%M)" >> /data/logs/extra.done
$P nets6.py --net siren --split c4_folds.json --name 'c4*' --arr /data/y/arr6v --out /data/out6 > /data/logs/six_siren_c4_early.log 2>&1; echo "siren c4 (early) exit $? $(date -u +%H:%M)" >> /data/logs/extra.done
