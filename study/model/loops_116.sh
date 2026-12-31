#!/bin/bash
# ds000116, second version of the EEG (the loop signals as extra sensors), Part K: CABLE and the MEL network inside the set, same steps and settings as for the common recipe
need() { until [ $(free -g | awk 'NR==2 {print $7}') -ge $1 ]; do sleep 5; done; }
V=/data/ev116l; E=$V/bridge009; mkdir -p /data/morlet116l /data/out/c4l
for l in cache confirm_ours feat2 mel raw65 raw7 y65; do ln -sfn /data/evidence/bridge009/$l $E/$l; done; ln -sfn /data/ev116/bridge009/heart $E/heart
for l in $(ls /data/evidence); do [ $l = bridge009 ] || ln -sfn /data/evidence/$l $V/$l; done
until grep -q "SET_DONE\|MISSING" /data/logs/b116l.log; do sleep 4; done; tail -n 1 /data/logs/b116l.log
export EVIDENCE=$V FOLDS=/data/folds2 FMRI2=/data/fmri2 EEG2=/data/eeg116/loops MORLET=/data/morlet116l
/data/code/bgf.sh l_morlet 1 morlet26.py $E/ds000116/eeg26 /data/morlet116l/c4 15; tail -n 2 /data/logs/l_morlet.log
(need 44; /data/code/bgv24.sh l_to 1 cablea.py C4 /data/out/c4l/to 13 all all to; tail -n 1 /data/logs/l_to.log; echo TO_DONE) &
need 22; SCALE=train /data/code/bgf.sh l_mel2 1 corrected.py C4 /data/out/c4l/mel2 6 mel2_mlp,mel2_ridge v26; tail -n 2 /data/logs/l_mel2.log; wait
cd /data/code/model24; mkdir -p /data/out/res116l; OUT=/data/out/res116l/new_people_ds000116_loops.json OMP_NUM_THREADS=8 /data/env/bin/python versus.py C4 cable=cable:/data/out/c4l/to mel2=fair:/data/out/c4l/mel2:mel2_mlp mel2ridge=fair:/data/out/c4l/mel2:mel2_ridge > /data/out/res116l/versus.txt 2>&1; echo LOOPS_DONE
