#!/bin/bash
# rebuild4.sh REST_DIR SLEEP_DIR : everything the models read, from the third cleaning, in new folders
set -u; REST=$1; SLEEP=$2; E=/data/evidence4/bridge009; mkdir -p $E /data/morlet4; L=/data/logs
for l in cache confirm_ours feat2 mel raw65 raw7 y65; do ln -sfn /data/evidence/bridge009/$l $E/$l; done
for l in $(ls /data/evidence); do [ $l = bridge009 ] || ln -sfn /data/evidence/$l /data/evidence4/$l; done
date -u +"start %H:%M"; cd /data/code/jne/build; export BRIDGE009=/data/code/bridge009
/data/env/bin/python build.py rest $REST /data/fmri2/rest $E/ds003768 15 > $L/b4_rest.log 2>&1; tail -1 $L/b4_rest.log; date -u +"rest features %H:%M"
/data/nbenv/bin/python build.py net rest $REST /data/fmri2/rest $E/ds003768 > $L/b4_net.log 2>&1; tail -1 $L/b4_net.log; date -u +"network files %H:%M"
( EVIDENCE=/data/evidence4 MORLET=/data/morlet4 /data/code/bgf.sh b4_morlet 1 simple.py cache /data/folds2/splits.json 'c3|*'; tail -2 $L/b4_morlet.log ) &
/data/env/bin/python build.py sleep $SLEEP /data/fmri2/sleep_used $E/sleep 14 > $L/b4_sleep.log 2>&1; tail -1 $L/b4_sleep.log; wait; date -u +"sleep features %H:%M"
echo REBUILD_DONE
