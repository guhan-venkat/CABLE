#!/bin/bash
# output after 3.2 s of further EEG on the 22 people; last in the queue, starts when lane B is done and memory is there
until grep -q LODO_ALL_DONE /data/logs/hub_q3.log && [ $(free -g | awk "NR==2 {print \$7}") -ge 40 ]; do sleep 20; done
B=/data/code/bgv14.sh; O=/data/out/c; export EVIDENCE=/data/evidence FOLDS=/data/code/bridge009/results
AHEAD=4 $B c_C1a_a4 1 cablea.py C1a $O/C1a_a4 10 all all tv
AHEAD=4 TASKS=first,other,gap $B c_C1a_wait 1 fill.py C1a $O/C1a_a4 $O/C1a_wait 8
echo C1A_WAIT_DONE
