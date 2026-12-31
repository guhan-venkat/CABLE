#!/bin/bash
# then.sh PID FOLD...    when the program PID has ended, the given folds of ds000116
P=$1; shift; while [ -d /proc/$P ]; do sleep 3; done; bash /data/code/gpuq/une_c4.sh "$@"
