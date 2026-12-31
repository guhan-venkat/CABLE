#!/bin/bash
# arms of the alignment at the two new sites with training on the development data alone (columns of table 2)
cd /data/code/model30; export OMP_NUM_THREADS=1 EVIDENCE=/data/ev_k2 FOLDS=/data/folds2; P=/data/env/bin/python; W=/home/ubuntu/w; S=$W/simple; V=$W/sites; N=/data/out/newsites
OUT=$W/res/arms_ZS1_ucl.json $P versus.py "ZS:nb>ucl" all own=nostate:$W/arms/ZS1_ucl/own raw=nostate:$W/arms/ZS1_ucl/raw level=nostate:$W/arms/ZS1_ucl/level popw=nostate:$W/arms/ZS1_ucl/popw fixed=nostate:$W/arms/ZS1_ucl/fixed stored=nostate:$N/one_to/one_h1 loud=net:$S/ZS_nb_ucl/loudness unebolt=net:$V/h1/unebolt mel2=net:$V/h1/mel2 siren=net:$V/h1/siren sparcnet=net:$V/h1/sparcnet > ~/logs/s_zs1_ucl.txt 2>&1 &
OUT=$W/res/arms_ZS1_odd.json $P versus.py "ZS:nb>odd" all own=nostate:$W/arms/ZS1_odd/own raw=nostate:$W/arms/ZS1_odd/raw level=nostate:$W/arms/ZS1_odd/level popw=nostate:$W/arms/ZS1_odd/popw fixed=nostate:$W/arms/ZS1_odd/fixed stored=nostate:$N/one_to/one_k2a loud=net:$S/ZS_nb_odd/loudness unebolt=net:$V/k2a/unebolt mel2=net:$V/k2a/mel2 siren=net:$V/k2a/siren sparcnet=net:$V/k2a/sparcnet > ~/logs/s_zs1_odd.txt 2>&1 &
wait; echo ZS1SCORED > ~/logs/zs1s.done
