#!/bin/bash
# V2, V3 and V7 in NATVIEW.        run_v3nat.sh prep|arms|six|lev "SPARCNET OPTIONS" "SIREN OPTIONS"
export NOLOCK=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 EVIDENCE=/data/natm/ev FOLDS=/data/natm/folds RESTAS=nat WORK=/data/keep_1230 SWAP=/data/natg/code/swap BRIDGE009=/data/natg/code/bridge009; W=/home/ubuntu/w; K=$W/v1/code; export MODEL=$K/model31; O=$W/v3; mkdir -p $O/log; P="$W/exch/env/bin/python -W ignore"
sed 's/a.extra else k, 7)/a.extra else k, 6)/; s/view(-1, g, 7)/view(-1, g, 6)/g' $W/exch/code/nets.py > $W/exch/code/nets6.py
nets() { cd $W/exch/code; export OMP_NUM_THREADS=2; for n in sparcnet siren; do o="$5"; [ $n = siren ] && o="$6"; for s in 42 2026 114514; do echo "$P cpu_nets.py $1 --net $n --split /data/natm/folds/c3_folds.json --name nat* --seeds $s --input $2 --sizes cable --maps $O/maps --arr $O/$3 --out $O/$4 $o > $O/log/$4_${n}_$s.log 2>&1"; done; done | xargs -P 6 -d '\n' -n 1 bash -c; for n in sparcnet siren; do o="$5"; [ $n = siren ] && o="$6"; $P cpu_nets.py $1 --net $n --split /data/natm/folds/c3_folds.json --name "nat*" --input $2 --sizes cable --maps $O/maps --arr $O/$3 --out $O/$4 $o | tail -n 1; done; }
case $1 in
prep) cd $K; export OMP_NUM_THREADS=4; for w in arr7 arr6 lev; do $P level_maps.py $w C3 $O/$( [ $w = lev ] && echo maps || echo $w ) > $O/log/prep_$w.log 2>&1 & done; wait; mkdir -p $O/maps/m01; ln -sfn $W/exch/maps/m01/c3 $O/maps/m01/nat; tail -qn 1 $O/log/prep_*.log;;
arms) cd $K; OMP_NUM_THREADS=2 CHUNKS=4 $P -u arms.py C3 $W/arms/nat 5 rawhp,popwfix,level all to > $O/log/arms.log 2>&1; tail -n 1 $O/log/arms.log;;
grid) cd $K; export OMP_NUM_THREADS=1; LEVEL=1 $P swap_level.py C3 $O/grid_lev 4 all maps:est,maps:mlp > $O/log/grid_lev.log 2>&1; SIX=1 $P swap_level.py C3 $O/grid_six 4 all maps:est,maps:mlp > $O/log/grid_six.log 2>&1; tail -qn 1 $O/log/grid_*.log;;
six) nets nets6.py m01 arr6 nets_six "--lr .01 --wd .5 --drop 0" "--lr .0003 --wd 2 --drop .3"; echo SIX_DONE;;
lev) nets nets.py lev arr7 nets_lev "$2" "$3"; echo LEV_DONE;;
esac
