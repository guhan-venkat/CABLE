#!/bin/bash
export EVIDENCE=/data/evidence OMP_NUM_THREADS=4; P=/data/env/bin/python; cd /data/code/model24
$P -u score_final.py C1a /data/out/f/gap_neurobolt.json with=/data/out/f/C1a_gap without=/data/out/f/C1a_gap0 fmri=/data/out/c/C1a_fmri_only > /data/out/f/gap_neurobolt.txt 2>&1 &
$P -u score_final.py C1a /data/out/f/known_neurobolt.json other=/data/out/f/C1a_known > /data/out/f/known_neurobolt.txt 2>&1 &
$P -u score_final.py C1a /data/out/f/known0_neurobolt.json other=/data/out/f/C1a_known0 > /data/out/f/known0_neurobolt.txt 2>&1 &
wait; echo HUB_SCORES_DONE
