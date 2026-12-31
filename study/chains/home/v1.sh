#!/bin/bash
# V1: the check of the body control, without any EEG model in the list          v1.sh check|score
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MODEL=/data/code/model31 SWAP=/data/code/swap FINE=1 MINVOL=150
W=/home/ubuntu/w; O=$W/v1; mkdir -p $O; cd /data/code/controls2; P="/data/env/bin/python -W ignore"
nb() { EVIDENCE=/data/evidence "$@"; }; ps() { EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 EEG2=/sleep/eeg2b FMRI2=/sleep/fmri2 "$@"; }; od() { EVIDENCE=/data/ev116 FOLDS=/data/folds2 EEG2=/data/eeg116/final FMRI2=/data/fmri2 "$@"; }; si() { EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 FMRI2=/data/fmri2 "$@"; }
if [ $1 = models ]; then
  nb $P bodymodels.py C1a $O/all_nb 7 to > $O/all_nb.log 2>&1 &
  ps $P bodymodels.py C3 $O/all_c3 6 to > $O/all_c3.log 2>&1 &
  od $P bodymodels.py C4 $O/all_c4 6 to > $O/all_c4.log 2>&1 &
  wait; tail -n 2 $O/all_*.log
fi
if [ $1 = check ]; then
  nb $P takeout.py C1a $O/check_nb.json heart=cable:/data/out/g/alone_C1a_to all=cable:$O/all_nb > $O/check_nb.txt 2>&1 &
  ps $P takeout.py C3 $O/check_c3.json heart=cable:/sleep/out/g/alone_C3_to all=cable:$O/all_c3 > $O/check_c3.txt 2>&1 &
  od $P takeout.py C4 $O/check_c4.json heart=cable:/data/out/c4/alone_to all=cable:$O/all_c4 > $O/check_c4.txt 2>&1 &
  si $P takeout.py "ZS:nb>ucl" $O/check_h1.json heart=cable:$W/alone_tv/h1a > $O/check_h1.txt 2>&1 &
  si $P takeout.py "ZS:nb>odd" $O/check_k2a.json heart=cable:$W/alone_tv/k2aa > $O/check_k2a.txt 2>&1 &
  wait; for k in nb c3 c4 h1 k2a; do echo "== $k"; grep -v "Hz\|semi\|smooth" $O/check_$k.txt | cut -c1-230; done
fi
if [ $1 = score ]; then
  export N_EMG=8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4; E="ens=avg:siren+sparcnet+mel2+unebolt"
  nb $P takeout.py C1a $O/body_nb.json cable=cable:/data/out/c/C1a_to one=nostate:$W/arms/C1a/own siren=net:/data/out/nets_pull/nets_test/siren sparcnet=net:/data/out/nets_pull/nets_test/sparcnet mel2=fair:/data/out/c/C1a_mel2:mel2_mlp unebolt=une:/data/out/une_c1a heart=cable:/data/out/g/alone_C1a_to all=cable:$O/all_nb raw=nostate:$W/arms/C1a/raw level=nostate:$W/arms/C1a/level popw=nostate:$W/arms/C1a/popw $E $(for k in maps_est maps_mlp morlet_est morlet_mlp; do echo $k=swap:/data/out/swap/C1a/$k; done) > $O/body_nb.txt 2>&1 &
  ps $P takeout.py C3 $O/body_c3.json cable=cable:/sleep/out/c/C3_to one=nostate:$W/arms/C3/own siren=net:/sleep/out/nets_pull/nets_c3/siren sparcnet=net:/sleep/out/nets_pull/nets_c3/sparcnet mel2=fair:/sleep/out/c/C3_mel2_train:mel2_mlp unebolt=une:/sleep/out/une_c3 heart=cable:/sleep/out/g/alone_C3_to all=cable:$O/all_c3 raw=nostate:$W/arms/C3/raw level=nostate:$W/arms/C3/level popw=nostate:$W/arms/C3/popw $E $(for k in maps_est maps_mlp morlet_est morlet_mlp; do echo $k=swap:/sleep/out/swap/C3/$k; done) > $O/body_c3.txt 2>&1 &
  od $P takeout.py C4 $O/body_c4.json cable=cable:/data/out/c4/to one=nostate:$W/arms/C4/own siren=net:/data/out/nets_pull/nets_c4/siren sparcnet=net:/data/out/nets_pull/nets_c4/sparcnet mel2=fair:/data/out/c4/mel2:mel2_mlp unebolt=une:/data/out/une_c4 heart=cable:/data/out/c4/alone_to all=cable:$O/all_c4 raw=nostate:$W/arms/C4/raw level=nostate:$W/arms/C4/level popw=nostate:$W/arms/C4/popw $E $(for k in maps_est maps_mlp morlet_est morlet_mlp; do echo $k=swap:$W/exch/swap116/$k; done) > $O/body_c4.txt 2>&1 &
  si $P takeout.py "ZS:nb>ucl" $O/body_h1.json cable=nostate:/data/out/newsites/cable_h1 one=nostate:$W/arms/ZS1_ucl/own siren=net:$W/sites/h1/siren sparcnet=net:$W/sites/h1/sparcnet mel2=net:$W/sites/h1/mel2 unebolt=net:$W/sites/h1/unebolt heart=cable:$W/alone_tv/h1a raw=nostate:$W/arms/ZS1_ucl/raw level=nostate:$W/arms/ZS1_ucl/level popw=nostate:$W/arms/ZS1_ucl/popw $E > $O/body_h1.txt 2>&1 &
  si $P takeout.py "ZS:nb>odd" $O/body_k2a.json cable=nostate:/data/out/newsites/cable_k2a one=nostate:$W/arms/ZS1_odd/own siren=net:$W/sites/k2a/siren sparcnet=net:$W/sites/k2a/sparcnet mel2=net:$W/sites/k2a/mel2 unebolt=net:$W/sites/k2a/unebolt heart=cable:$W/alone_tv/k2aa raw=nostate:$W/arms/ZS1_odd/raw level=nostate:$W/arms/ZS1_odd/level popw=nostate:$W/arms/ZS1_odd/popw $E > $O/body_k2a.txt 2>&1 &
  wait; for k in nb c3 c4 h1 k2a; do echo "== $k"; sed -n 1p $O/body_$k.txt | cut -c1-300; tail -n 1 $O/body_$k.txt | cut -c1-120; done
fi
