#!/bin/bash
cd /data/code/model30; export OMP_NUM_THREADS=1; P=/data/env/bin/python; W=/home/ubuntu/w; S=$W/simple; V=$W/sites; N=/data/out/newsites
for d in C3 C4; do p=$(echo $d | tr C c); for k in loudness drowsy; do mkdir -p $W/simple2/$d/$k; for f in $S/$d/$k/*.npz; do ln -sf $f $W/simple2/$d/$k/${p}_$(basename $f); done; done; done; Z=$W/simple2
EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 OUT=$W/res/t1_ds003768.json $P versus.py C3 all cable=cable:/sleep/out/c/C3_to loud=net:$Z/C3/loudness drowsy=net:$Z/C3/drowsy unebolt=une:/sleep/out/une_c3 mel2=fair:/sleep/out/c/C3_mel2_train:mel2_mlp siren=net:/sleep/out/nets_pull/nets_c3/siren sparcnet=net:/sleep/out/nets_pull/nets_c3/sparcnet > ~/logs/s_c3.txt 2>&1 &
EVIDENCE=/data/ev116 FOLDS=/data/folds2 OUT=$W/res/t1_ds000116.json $P versus.py C4 all cable=cable:/data/out/c4/to loud=net:$Z/C4/loudness drowsy=net:$Z/C4/drowsy unebolt=une:/data/out/une_c4 mel2=fair:/data/out/c4/mel2:mel2_mlp siren=net:/data/out/nets_pull/nets_c4/siren sparcnet=net:/data/out/nets_pull/nets_c4/sparcnet > ~/logs/s_c4.txt 2>&1 &
export EVIDENCE=/data/ev_k2 FOLDS=/data/folds2
OUT=$W/res/t1_h1.json $P versus.py "ZS:nb>ucl" all cable=nostate:$N/one_to/one_h1 loud=net:$S/ZS_nb_ucl/loudness drowsy=net:$S/ZS_nb_ucl/drowsy unebolt=net:$V/h1/unebolt mel2=net:$V/h1/mel2 siren=net:$V/h1/siren sparcnet=net:$V/h1/sparcnet > ~/logs/s_h1.txt 2>&1 &
OUT=$W/res/t1_k2a.json $P versus.py "ZS:nb>odd" all cable=nostate:$N/one_to/one_k2a loud=net:$S/ZS_nb_odd/loudness drowsy=net:$S/ZS_nb_odd/drowsy unebolt=net:$V/k2a/unebolt mel2=net:$V/k2a/mel2 siren=net:$V/k2a/siren sparcnet=net:$V/k2a/sparcnet > ~/logs/s_k2a.txt 2>&1 &
wait
