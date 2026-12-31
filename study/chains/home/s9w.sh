#!/bin/bash
# S9 on the work machine: gaps from the fMRI around them and heart rate, without the EEG (first member)
cd /data/code/model31; P=/data/env/bin/python; O=/home/ubuntu/w/s9; mkdir -p $O; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 EVID="[[0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032, 0.0064]]" SHAMGAPS="[]"
need() { until [ $(free -g | awk "NR==2 {print \$7}") -ge $1 ]; do sleep 5; done; }
$P - <<E
# the UCL population file has no picked_nostate: a copy with the key (g = 0, the same penalty choice)
import numpy as np, os
f = "/sleep/out/c/ZS_ucl_g0/ucl.npz"; z = np.load(f, allow_pickle=True); os.makedirs("$O/ucl_pop0", exist_ok=True); d = {k: z[k] for k in z.files}; d.setdefault("picked_nostate", d["picked"]); np.savez("$O/ucl_pop0/ucl.npz", **d); print(d["picked"], d["picked_nostate"])
E
one() { n=$1; s=$2; h=$3; need 20; NOEEG=1 HEART=$h $P -u cablea.py $s $O/${n}_pop 5 all m01 tv > ~/logs/s9_${n}_pop.log 2>&1; need 20; NOEEG=1 OFFLINE=1 TASKS=gap,motion $P -u fill.py $s $O/${n}_pop $O/${n}_gap 5 all m01 tv > ~/logs/s9_${n}_gap.log 2>&1; echo $n >> ~/logs/s9w.done; }
export FOLDS=/data/folds2 EVIDENCE=/data/ev116; one C4 C4 /data/out/c4/tv
export EVIDENCE=/sleep/evidence4; one C3 C3 /sleep/out/c/C3_tv
one ucl "ZS:nb+rest>ucl" $O/ucl_pop0
unset FOLDS; export EVIDENCE=/data/evidence; one C1a C1a /data/out/c/C1a_tv
echo S9W_DONE >> ~/logs/s9w.done
