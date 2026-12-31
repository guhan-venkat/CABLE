#!/bin/bash
# V3 and V7: SIREN and SPaRCNet in the development, Penn State and oddball data, on processors.
#    run_v3nets.sh six PROCS                                       CABLE's features, trained on six regions without the global signal
#    run_v3nets.sh lev PROCS "SPARCNET OPTIONS" "SIREN OPTIONS"    features without whitening
export NOLOCK=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 BRIDGE009=/data/code/bridge009; W=/home/ubuntu/w; O=$W/v3; mkdir -p $O/log; P="/data/env/bin/python -W ignore"; cd $W/exch/code
sed 's/a.extra else k, 7)/a.extra else k, 6)/; s/view(-1, g, 7)/view(-1, g, 6)/g' nets.py > nets6.py
sp="${3:---lr .01 --wd .5 --drop 0}"; si="${4:---lr .0003 --wd 2 --drop .3}"; [ $1 = six ] && a="nets6.py m01 arr6 nets_six" || a="nets.py lev arr7 nets_lev"; set -- $1 $2 $a
one() { echo "EVIDENCE=$1 $P cpu_nets.py $prog --net $2 --split $3 --name '$4' --seeds $5 --input $inp --sizes cable --maps $O/maps --arr $O/$arr --out $O/$out $6"; }
prog=$3; inp=$4; arr=$5; out=$6; L=$O/log/$out.list; rm -f $L
for n in sparcnet siren; do o="$sp"; [ $n = siren ] && o="$si"
 for s in 42 2026 114514; do
  for k in 0 1 2; do one /data/evidence $n /data/keep_1230/gpu5/code/gpu/splits.json 'nb|loso_*' $s "$o" >> $L; done
  one /sleep/evidence4 $n /data/folds2/c3_folds.json 'c3*' $s "$o" >> $L; one /sleep/evidence4 $n /data/folds2/c3_folds.json 'c3*' $s "$o" >> $L
  one /data/ev116 $n /data/folds2/c4_folds.json 'c4*' $s "$o" >> $L; one /data/ev116 $n /data/folds2/c4_folds.json 'c4*' $s "$o" >> $L
 done; done
awk '{print $0" > '$O/log/${out}'_"NR".log 2>&1"}' $L | sort -t_ -k2,2 -s | xargs -P $2 -d '\n' -n 1 bash -c
for n in sparcnet siren; do o="$sp"; [ $n = siren ] && o="$si"; for q in "/data/evidence /data/keep_1230/gpu5/code/gpu/splits.json nb|loso_*" "/sleep/evidence4 /data/folds2/c3_folds.json c3*" "/data/ev116 /data/folds2/c4_folds.json c4*"; do set -f; r=($q); set +f; bash -c "$(one ${r[0]} $n ${r[1]} "${r[2]}" 42,2026,114514 "$o")" | tail -n 1; done; done; echo NETS_DONE $out
