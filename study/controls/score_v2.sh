#!/bin/bash
# V2: r per person of all six cells and of the raw model, with the networks beside them
export OMP_NUM_THREADS=4 MODEL=/data/code/model31; W=/home/ubuntu/w; O=$W/v2/res; mkdir -p $O; cd /data/code/model31; P="/data/env/bin/python -W ignore"; A() { for k in own fixed popw popwfix level rawhp raw; do echo $k=nostate:$W/arms/$1/$k; done; }
EVIDENCE=/data/evidence OUT=$O/C1a.json $P versus.py C1a all $(A C1a) > $O/C1a.txt 2>&1 &
EVIDENCE=/sleep/evidence4 FOLDS=/data/folds2 EEG2=/sleep/eeg2b OUT=$O/C3.json $P versus.py C3 all $(A C3) > $O/C3.txt 2>&1 &
EVIDENCE=/data/ev116 FOLDS=/data/folds2 OUT=$O/C4.json $P versus.py C4 all $(A C4) > $O/C4.txt 2>&1 &
for t in ucl odd; do EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 OUT=$O/ZS1_$t.json $P versus.py "ZS:nb>$t" all $(A ZS1_$t) > $O/ZS1_$t.txt 2>&1 & EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 OUT=$O/ZS_$t.json $P versus.py "ZS:nb+rest>$t" all $(A ZS_$t) > $O/ZS_$t.txt 2>&1 & done; wait
for f in $O/*.txt; do echo "== $f"; grep -v "^ *minus\|^$" $f | head -12 | cut -c1-150; done
