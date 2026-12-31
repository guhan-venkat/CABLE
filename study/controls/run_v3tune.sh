#!/bin/bash
# V3: eight other settings for each network on the features without whitening, 17 development people, six folds
export NOLOCK=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 BRIDGE009=/data/code/bridge009 EVIDENCE=/data/evidence; W=/home/ubuntu/w; O=$W/v3; T=$O/tune; mkdir -p $T/plans $O/log; P="/data/env/bin/python -W ignore"; cd $W/exch/code; cp /data/code/fair30/nets_tune.py .
$P - <<Q
import json
G = dict(sparcnet=[(.01, .5, 0), (.003, .5, 0), (.03, .5, 0), (.01, .1, 0), (.01, 2, 0), (.01, .5, .3), (.003, 2, .3), (.003, .1, 0), (.001, .5, 0)], siren=[(.0003, 2, .3), (.0001, 2, .3), (.001, 2, .3), (.0003, .5, .3), (.0003, 5, .3), (.0003, 2, 0), (.0003, 2, .5), (.001, .5, .5), (.0001, .5, 0)])
for n, q in G.items():
    for i, (lr, wd, dr) in enumerate(q):
        for f in (0, 1, 2), (3, 4, 5): open(f"$T/plans/{n}_{i}_{f[0]}.jsonl", "w").write(json.dumps(dict(input="lev", sizes="cable", maps="$O/maps", arr="$O/arr7", lr=lr, wd=wd, drop=dr, folds=f, seeds=[42])) + "\n")
Q
ls $T/plans | while read f; do n=${f%%_*}; echo "$P cpu_nets.py nets_tune.py run $n $T/plans/$f $T > $O/log/tune_${f%.jsonl}.log 2>&1"; done | xargs -P ${1:-10} -d '\n' -n 1 bash -c
echo TUNE_ALL_DONE
