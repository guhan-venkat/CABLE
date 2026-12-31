#!/bin/bash
# The whole heartbeat test, EEG only, about 5 minutes on 16 cores. Needs the public files (UCL_SRC) and the EEG stage of ../ucl.py (UCL_OUT).
#   UCL_HEART=/data/heart bash run.sh [PYTHON]      -> UCL_HEART/{heart.jsonl,results.txt,logs}
# newstep.py, the comparison with the new step of ../../eeg/clean768.py, is run by hand afterwards; its results are in newstep.txt.
set -euo pipefail
cd "$(dirname "$0")"; P=${1:-/data/env/bin/python}; export UCL_HEART=${UCL_HEART:-/data/heart}; L=$UCL_HEART/logs; mkdir -p "$L"; rm -f "$UCL_HEART/heart.jsonl"
$P before.py 4 > "$L/before.log"
$P timing.py 32,35 > "$L/timing.log"
IDS="32 35 36 37 38 39 40 42 43 44 45 46 47 48 49 50"
for i in $IDS; do echo $i; done | OMP_NUM_THREADS=2 xargs -P 4 -I{} sh -c "$P segment.py {} > $L/segment_{}.log && $P kernel.py {} 15 > $L/kernel_{}.log"
$P heart.py 4 > "$L/heart.log"
OMP_NUM_THREADS=4 $P leftover.py 3 > "$L/leftover.log"
OMP_NUM_THREADS=8 $P realedges.py > "$L/realedges.log"
$P summary.py "$UCL_HEART/heart.jsonl" > "$L/summary.log"
{ echo "UCL set, heartbeat step, EEG only. Made by run.sh; what each part tests is written at the top of its script."
  echo; echo "== timing.py: is person 32's export cut at the right sample (35 for comparison)"; cat "$L/timing.log"
  echo; echo "== kernel.py: the authors' step written as weights on 31 beats, this beat in the middle"; for i in $IDS; do cat "$L/kernel_$i.log"; done
  echo; echo "== segment.py: where a beat's segment starts"; for i in $IDS; do head -1 "$L/segment_$i.log"; done
  echo; echo "== heart.py and summary.py: EEG without artefact through the step (AAS the authors', OBS that of ds003768), and the rebuilt step against the export"; cat "$L/summary.log"
  echo; echo "== leftover.py: heartbeat left"; tail -5 "$L/leftover.log"
  echo; echo "== realedges.py: jumps at the window edges, first and last volumes of the export"; cat "$L/realedges.log"; } > "$UCL_HEART/results.txt"
echo "written $UCL_HEART/results.txt"
