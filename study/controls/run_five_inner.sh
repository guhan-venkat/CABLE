#!/bin/bash
# first member of CABLE: every training person of BOLDFlow's folds predicted by a model fitted without that person (Part W, c)
until grep -q bf ~/w/five/log/done 2>/dev/null; do sleep 5; done
cd /data/code/model31; export TARGETS=65 EVIDENCE=/data/evidence
FOLDS=$HOME/w/five/folds_bf/inner nice -n 5 /data/env/bin/python -u cablea.py C1b $HOME/w/five/out/inner 6 all m01 to > ~/w/five/log/inner.out 2>&1; echo "EXIT $? inner $(date -u +%H:%M)" >> ~/w/five/log/done
