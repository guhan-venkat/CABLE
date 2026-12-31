#!/bin/bash
# CABLE on 64 regions in the five folds of BOLDFlow (Part W of PROTOCOL.md)
cd /data/code/model31; export TARGETS=65 EVIDENCE=/data/evidence; mkdir -p ~/w/five/log
FOLDS=$HOME/w/five/folds_bf nice -n 5 /data/env/bin/python -u cablea.py C1a $HOME/w/five/out/bf 5 all all to > ~/w/five/log/bf.out 2>&1; echo "EXIT $? bf $(date -u +%H:%M)" >> ~/w/five/log/done
