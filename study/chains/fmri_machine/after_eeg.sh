#!/bin/bash
# when the EEG stage is done: spectra for the late runs, the sleepiness readout, then the second half of the fMRI
while ! grep -q EXIT /data/logs/eeg.log; do sleep 5; done
setsid nohup /data/code/run.sh fmri_b 4 fmri 4 sub-16,sub-17,sub-18,sub-19,sub-20,sub-22,sub-23,sub-24,sub-25,sub-26,sub-27,sub-28,sub-29,sub-30,sub-31,sub-32,sub-33 > /dev/null 2>&1 < /dev/null &
/data/code/spec.sh 6
cd /data/code/sleep; OMP_NUM_THREADS=8 /data/env/bin/python stager.py > /data/logs/stager.log 2>&1; echo "EXIT $?" >> /data/logs/stager.log
