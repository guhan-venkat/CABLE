#!/bin/bash
# stop my hanging run (ids seen before) and look at what fills the disk
kill 77037 106423 2>/dev/null; for c in $(ps -o pid= --ppid 106424); do kill $c 2>/dev/null; done; kill 106424 2>/dev/null; sleep 2
ps -eo pid,args | grep "cablea.py\|c3_chain3" | grep -v grep | cut -c1-120
du -sh /data/evidence3 /data/evidence4 /data/morlet3 /data/morlet4 /data/eeg2 /data/eeg2_dev /data/eeg2b /data/out /data/raw /data/fmri2 2>/dev/null
echo links into the old folders:; find /data -maxdepth 6 -type l \( -lname '*evidence3*' -o -lname '*morlet3*' -o -lname '*/data/eeg2/*' -o -lname '*/data/eeg2' -o -lname '*eeg2_dev*' \) 2>/dev/null | head
echo scripts that name them:; grep -ls "evidence3\|morlet3\|eeg2_dev\|/data/eeg2/" /data/code/*.sh /data/code/*/*.py 2>/dev/null | head -20
ls -la /data/evidence3/bridge009 /data/evidence4/bridge009 | cut -c25- | head -30
ps -eo pid,etimes,args | grep "/data/env\|/data/une" | grep -v grep | cut -c1-120 | head
free -g | sed -n 2p
