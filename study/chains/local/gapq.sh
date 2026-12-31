#!/bin/bash
# gapq.sh SET NAME FD_FORM WITH WITHOUT FMRI   (EVIDENCE, FOLDS, MODEL from the caller)
cd $MODEL; Q=/data/code/questions; O=/data/out/questions; P=/data/env/bin/python; export OMP_NUM_THREADS=4
$P $Q/gap_regions.py "$1" $O/gap_regions_$2.json with=$4 without=$5 fmri=$6 > $O/gap_regions_$2.txt 2>&1
CLEAN=0 $P $Q/moved.py "$1" $O/moved_$2.json "$3" with=$4 without=$5 fmri=$6 > $O/moved_$2.txt 2>&1
CLEAN=1 $P $Q/moved.py "$1" $O/moved_$2_clean.json "$3" with=$4 without=$5 fmri=$6 > $O/moved_$2_clean.txt 2>&1
echo DONE $2
