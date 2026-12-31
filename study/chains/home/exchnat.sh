#!/bin/bash
# Part U, NATVIEW: Morlet energies, CABLE's maps, targets, then SIREN and SPaRCNet on the maps (processors) and the grid of swap.py
export EVIDENCE=/data/natm/ev FOLDS=/data/natm/folds MORLET=/home/ubuntu/w/exch/morlet BRIDGE009=/data/natg/code/bridge009 NOLOCK=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=/home/ubuntu/w/exch; mkdir -p $W/log $W/nets $W/maps $W/arr/nat $W/morlet; P="$W/env/bin/python -W ignore"; cd $W/code
( OMP_NUM_THREADS=1 $P morlet26.py /data/natm/eeg26 $W/morlet/c3 8 > $W/log/morlet.log 2>&1; tail -n 1 $W/log/morlet.log ) &
OMP_NUM_THREADS=8 $P nets_maps.py m01 c3 $W/maps > $W/log/maps.log 2>&1; tail -n 1 $W/log/maps.log; ln -sfn $W/maps/m01/c3 $W/maps/m01/nat
$P - <<Q
import json, numpy as np, os
d = json.load(open("/data/natm/folds/c3_folds.json")); n = 0
for r in d["runs"]:
    y = np.load(f"/data/natm/ev/bridge009/ds003768/cache3/{r}.npz")["Ynb"].astype(np.float32); T = len(y); np.savez(f"$W/arr/nat/{r}.npz", sel=np.arange(T), ev=np.zeros(T, int), y65=y, seven=np.arange(7)); n += 1
print("ARR", n)
Q
wait
( cd $W/swap && OMP_NUM_THREADS=1 MODEL=/data/natg/code/model24 $P -u swap.py C3 $W/swapout 4 all morlet:est,morlet:mlp,maps:est,maps:mlp > $W/log/swap.log 2>&1 ) &
export OMP_NUM_THREADS=2
for n in siren sparcnet; do o="--lr .0003 --wd 2 --drop .3"; [ $n = sparcnet ] && o="--lr .01 --wd .5 --drop 0"
 for s in 42 2026 114514; do echo "$P cpu_nets.py nets.py --net $n --split /data/natm/folds/c3_folds.json --name nat* --seeds $s --input m01 --sizes cable --maps $W/maps --arr $W/arr --out $W/nets $o > $W/log/${n}_$s.log 2>&1"; done; done | xargs -P 6 -d '\n' -n 1 bash -c
wait; echo EXCHNAT_DONE
