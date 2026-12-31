#!/bin/bash
cd /data/evidence3/bridge009
for d in ds003768 sleep; do for s in cache3 nbfmt/EEG nbfmt/fMRI_difumo; do [ -d $d/$s ] && echo "$d/$s $(ls $d/$s | wc -l) files $(cd $d/$s && ls | sort | xargs -P 8 -n 4 sha256sum | sort -k2 | sha256sum | cut -c1-16)"; done; done
for d in rest sleep; do for w in eeg2 fmri2; do echo "$w/$d $(ls /data/$w/$d/*.npz | wc -l) files $(cd /data/$w/$d && ls *.npz | sort | xargs -P 8 -n 4 sha256sum | sort -k2 | sha256sum | cut -c1-16)"; done; done
echo "clean768.py $(sha256sum /data/code/final/clean768.py | cut -c1-16)"; for f in /data/folds2/*.json; do echo "$(basename $f) $(sha256sum $f | cut -c1-16)"; done; echo DONE
