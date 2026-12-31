#!/bin/bash
# ds003768, first chain, continued: the sleep runs need about 7 GB per process, so 6 at a time
B=/data/code/bgv14.sh; F=/data/code/bgf.sh; O=/data/out/c; export EVIDENCE=/data/evidence4 FOLDS=/data/folds2 MORLET=/data/morlet4
miss=$(for m in m01 m02 m03 m04 m05 m06 m07 m08 m09 m10 m11 m12; do [ $(ls $O/C3sleep/parts/*__$m.npz 2>/dev/null | wc -l) -lt 11 ] && echo $m; done | paste -sd,)
echo "missing members: $miss"
[ -n "$miss" ] && $B c_C3sleep_miss 1 cablea.py C3sleep $O/C3sleep 6 all $miss tv
rm -f $O/C3sleep/c3_*.npz
$B c_C3sleep 1 cablea.py C3sleep $O/C3sleep 6 all all tv
echo SLEEP_DONE
TASKS=other $B c_C3_other 1 fill.py C3 $O/C3_tv $O/C3_other 12
OFFLINE=1 TASKS=gap $B c_C3_gap_off 1 fill.py C3 $O/C3_tv $O/C3_gap_off 12
$B c_C3_fmri_only 1 fmri_only.py C3 $O/C3_fmri_only 12
echo CHAIN1_DONE
