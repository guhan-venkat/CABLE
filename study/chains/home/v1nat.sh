#!/bin/bash
# V1 in NATVIEW          v1nat.sh models|check|score
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MODEL=/data/natg/code/model29 SWAP=/data/natg/code/swap FINE=1 MINVOL=150 EVIDENCE=/data/natm/small FOLDS=/data/natm/folds NATNAMES=/data/natm/names.json BODY=/data/nat/body FMRI2=/data/nat
W=/home/ubuntu/w; O=$W/v1; mkdir -p $O; cd $W/v1/code; P="$W/exch/env/bin/python -W ignore"
[ $1 = models ] && $P bodymodels.py C3 $O/all_nat 8 to 2>&1 | tail -n 3
[ $1 = check ] && $P takeout.py C3 $O/check_nat.json heart=cable:/data/natm/alone_to all=cable:$O/all_nat 2>&1 | tee $O/check_nat.txt | grep -v "Hz\|semi\|smooth" | cut -c1-240
if [ $1 = score ]; then A=/data/keep_1230/arms/nat
  OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 $P takeout.py C3 $O/body_nat.json cable=cable:/data/natm/out/to one=nostate:$A/own siren=net:/data/natm/nets8/siren sparcnet=net:/data/natm/nets8/sparcnet mel2=fair:/data/natm/mel2:mel2_mlp unebolt=une:/data/natm/une heart=cable:/data/natm/alone_to all=cable:$O/all_nat raw=nostate:$A/raw level=nostate:$A/level popw=nostate:$A/popw ens=avg:siren+sparcnet+mel2+unebolt $(for k in maps_est maps_mlp morlet_est morlet_mlp; do echo $k=swap:$W/exch/swapout/$k; done) > $O/body_nat.txt 2>&1; sed -n 1p $O/body_nat.txt | cut -c1-300; tail -n 1 $O/body_nat.txt | cut -c1-120
fi
