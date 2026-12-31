#!/bin/bash
# NATVIEW (Part M) on the CPU machine: the files UnEBOLT's loader reads, the arrays of the raw-EEG networks, Morlet energies, and MEL (network and ridge)
O=/data/natm; W=$O/evnet/bridge009/ds003768; mkdir -p $W /data/arrN/c3 /data/morletN /data/out/natm; ln -sfn $O/eeg26 $W/eeg26
cd /data/code/jne/build; BRIDGE009=/data/code/bridge009 /data/nbenv/bin/python build.py net oddball $O/eeg26 $O/fmri $W > /data/logs/net_nat.log 2>&1; tail -n 1 /data/logs/net_nat.log
export ARR=/data/arrN UNEREPO=/data/unerepo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; cd /data/unerepo; ls $O/eeg26 | sed 's/.npz//' > $O/scans.txt
EVIDENCE=$O/evnet /data/uneenv/bin/python /data/code/une14/une_prep.py c3 $(head -1 $O/scans.txt) > /data/logs/prep_nat.log 2>&1                 # one alone first: it makes the links that the others share
tail -n +2 $O/scans.txt | EVIDENCE=$O/evnet xargs -P 10 -n 6 /data/uneenv/bin/python /data/code/une14/une_prep.py c3 >> /data/logs/prep_nat.log 2>&1
mv $ARR/c3 $ARR/nat; ls $ARR/nat/*.npz | wc -l; echo ARRAYS_DONE
/data/env/bin/python -c "import json; d = json.load(open('$O/folds/splits.json')); json.dump({k.replace('nat|', 'c3|'): v for k, v in d.items()}, open('$O/folds/splits_c3.json', 'w'))"      # simple.py reads the EEG files of the loader under the label of ds003768
export FOLDS=$O/folds MORLET=/data/morletN; EVIDENCE=$O/evnet /data/code/bgf.sh nat_morlet 1 simple.py cache $O/folds/splits_c3.json "c3|*"; tail -n 1 /data/logs/nat_morlet.log; ls $MORLET/c3 | wc -l
EVIDENCE=$O/small SCALE=train /data/code/bgf.sh nat_mel2 1 corrected.py C3 /data/out/natm/mel2 8 mel2_mlp,mel2_ridge v26; tail -n 1 /data/logs/nat_mel2.log; ls /data/out/natm/mel2 | wc -l; echo NET_NAT_DONE
