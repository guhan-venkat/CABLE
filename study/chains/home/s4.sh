#!/bin/bash
# S4: linear model and both MEL models on old and new EEG x old and new fMRI of ds000116
until [ -f ~/logs/next2.done ]; do sleep 3; done; P=/data/env/bin/python; W=/home/ubuntu/w; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 FOLDS=/data/folds2
cd /data/code/controls; $P -u s4_versions.py > ~/logs/s4_ev.log 2>&1
mkdir -p $W/morlet_old/c4 $W/morlet_new; cp -n /data/bench/morlet/c4/*.npz $W/morlet_old/c4/; ln -sfn /data/morlet116/c4 $W/morlet_new/c4
cd /data/code/fair30; EVIDENCE=/data/evidence MORLET=$W/morlet_old $P - > ~/logs/s4_mor.log 2>&1 <<E
import sys, json; sys.path.insert(0, "/data/code/fair30")
import simple; from pathlib import Path
for n in json.loads(Path("/data/folds2/c4_folds.json").read_text())["runs"]:
    if not (simple.CACHE / f"c4/{n}.npz").exists(): print("made", simple.cache_one(("c4", n)) if hasattr(simple, "cache_one") else "?", n)
E
for c in oo on no; do
  E=$W/ev_s4/$c; (cd /data/code/model30; EVIDENCE=$E $P -u cablea.py C4 $W/s4/$c 6 all m01 to > ~/logs/s4_$c.log 2>&1)
  M=$([ ${c:0:1} = o ] && echo $W/morlet_old || echo $W/morlet_new); (cd /data/code/fair30; SCALE=train MORLET=$M EVIDENCE=$E $P -u corrected.py C4 $W/s4/mel_$c 6 mel2_mlp,mel2_ridge v26 > ~/logs/s4_mel_$c.log 2>&1)
done; echo S4_DONE > ~/logs/s4.done
