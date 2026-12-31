#!/bin/bash
# Part M on nat: all models that are there.   score_m.sh NAME=KIND:PATH ...
export EVIDENCE=/data/natm/small FOLDS=/data/natm/folds OMP_NUM_THREADS=8 SWAP=/data/natg/code/swap; cd /data/natg/code/model24; P=/data/env/bin/python; O=/data/natm/res; mkdir -p $O
[ -d /data/natm/alone_to ] || OMP_NUM_THREADS=2 $P -u heart_alone.py C3 /data/natm/alone_to 6 to both 2>&1 | tail -1
OUT=$O/new_people_natview.json $P versus.py C3 "$@" 2>&1 | tee $O/versus.txt
$P noheart.py C3 $O/noheart_natview.json "$@" > $O/noheart.txt 2>&1
$P noglobal.py C3 $O/noglobal_natview.json "$@" > $O/noglobal.txt 2>&1
$P with_heart.py C3 $O/with_heart_natview.json /data/natm/alone_to "$@" > $O/with_heart.txt 2>&1; echo SCORED
