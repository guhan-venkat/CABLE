#!/bin/bash
# Part Z on desk: waits for the matrices and for the CABLE fits of Part Y, then fits the new arms in the three sets and scores them. Results are copied to the volume without parts.
export WORK=$HOME/w OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 MODEL=/data/code/model31 BRIDGE009=/data/code/bridge009 NOLOCK=1; P="/data/env/bin/python -W ignore -u"; cd $HOME/z; O=$HOME/z/arms; mkdir -p $O log res
until grep -q CROSS_DONE log/done 2>/dev/null && grep -q SIXDESK_DONE $HOME/y/log/done 2>/dev/null; do sleep 15; done
nb() { env EVIDENCE=/data/evidence "$@"; }; c3() { env EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 EEG2=/sleep/eeg2b FMRI2=/sleep/fmri2 "$@"; }; c4() { env EVIDENCE=/data/ev116 FOLDS=/data/folds2 EEG2=/data/eeg116/final FMRI2=/data/fmri2 "$@"; }
A=selfw,othw,othfix,strw; K=/data/keep_1230/arms
for s in C3 C4 C1a; do
  f=c3; [ $s = C4 ] && f=c4; [ $s = C1a ] && f=nb; CHUNKS=3 $f $P arms.py $s $O/$s ${1:-3} $A all to > log/arms_$s.log 2>&1
  sir=/data/out/nets_pull/nets_test/siren; [ $s = C3 ] && sir=/sleep/out/nets_pull/nets_c3/siren; [ $s = C4 ] && sir=/data/out/nets_pull/nets_c4/siren
  $f $P score_other.py $s res/$s.json selfw=$O/$s/selfw othw=$O/$s/othw othfix=$O/$s/othfix strw=$O/$s/strw own=$K/$s/own popw=$K/$s/popw level=$K/$s/level siren=$sir:net > log/score_$s.log 2>&1
  mkdir -p /data/keep_1230/z/$s; for a in selfw othw othfix strw; do mkdir -p /data/keep_1230/z/$s/$a; cp $O/$s/$a/*.npz /data/keep_1230/z/$s/$a/; done; cp -r res log /data/keep_1230/z/; echo "$s done $(date -u +%H:%M)" >> log/done
done; echo ZDESK_DONE >> log/done
