#!/bin/bash
# fingerprints of the final data (first 16 characters of the sha256 of the sorted list of file hashes)
fp() { echo "$1 $(ls $2 | wc -l) files $(cd $2 && ls | sort | grep -v '^log$' | xargs -P 8 -n 4 sha256sum | sort -k2 | sha256sum | cut -c1-16)"; }
E=/data/evidence4/bridge009
for s in ds003768/cache3 ds003768/nbfmt/EEG ds003768/nbfmt/fMRI_difumo sleep/cache3; do [ -d $E/$s ] && fp $s $E/$s; done
fp eeg2b/rest /data/eeg2b/rest; fp eeg2b/sleep /data/eeg2b/sleep; fp fmri2/rest /data/fmri2/rest; fp fmri2/sleep /data/fmri2/sleep; fp morlet4/c3 /data/morlet4/c3
for f in /data/folds2/{c3_folds,sleep_runs,confirm_splits,splits}.json; do echo "$(basename $f) $(sha256sum $f | cut -c1-16)"; done; echo SUMS_DONE
