#!/bin/bash
# export check of the network files made from the third cleaning; N parts side by side
N=$1; cd /data/code/jne/eeg; export NEUROBOLT=/data/nbrepo NEUROBOLT_DATA=/data/nbnames; O=/data/check/rest4; rm -rf $O; mkdir -p $O
for k in $(seq 0 $((N-1))); do /data/nbenv/bin/python export_check.py run /data/evidence4/bridge009/ds003768/nbfmt 2.1 $O/$k.jsonl --folds /data/folds2/c3_folds.json --eeg "/data/eeg2b/rest/sub-{s:02d}_run-{r}.npz" --fmri "/data/fmri2/rest/sub-{s:02d}-run{r}.npz" --of $N --part $k > $O/$k.log 2>&1 & done; wait
cat $O/*.jsonl > $O/all.jsonl; /data/nbenv/bin/python export_check.py report $O/all.jsonl > $O/report.txt 2>&1; echo CHECK_DONE >> $O/report.txt
