#!/bin/bash
# Part Y: score what is there. six_score.sh SETS...   networks expected in ~/y/nets/{set}/{siren,sparcnet} (npz of one set each)
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 MODEL=/data/code/model31; P="/data/env/bin/python -W ignore -u"; Y=$HOME/y; S=$Y/score; mkdir -p $S; cd /data/code/controls2
nb() { env EVIDENCE=/data/evidence "$@"; }; c3() { env EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 EEG2=/sleep/eeg2b FMRI2=/sleep/fmri2 "$@"; }; c4() { env EVIDENCE=/data/ev116 FOLDS=/data/folds2 EEG2=/data/eeg116/final FMRI2=/data/fmri2 "$@"; }
list() { local s=$1 b=$2; local a=""; for n in siren sparcnet; do [ -d $Y/nets/$s/$n ] && a="$a $n=$Y/nets/$s/$n"; done; for n in morlet_est morlet_mlp; do [ -d $b/grid/$n ] && a="$a $n=$b/grid/$n"; [ -d $b/grid/$s/$n ] && a="$a $n=$b/grid/$s/$n"; done; c=$b/cable; [ -d $b/cable/$s ] && c=$b/cable/$s; ls $c/*.npz > /dev/null 2>&1 && a="$a cable=$c:ens"; echo $a; }
for s in "$@"; do case $s in
 C4) c4 $P score_own6.py C4 $S/own_ds000116.json $(list C4 $Y);;
 C3) c3 $P score_own6.py C3 $S/own_ds003768.json $(list C3 $Y);;
 C1a) nb $P score_own6.py C1a $S/own_neurobolt.json $(list C1a $Y);;
 nat) c3 env YFILE=$HOME/y_nat/nat_y.npz $P score_own6.py C3 $S/own_natview.json $(list nat $HOME/y_nat);;
esac; done
