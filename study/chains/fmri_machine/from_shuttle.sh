#!/bin/bash
rsync -a /shuttle/evidence/bridge009/ /data/evidence/bridge009/ && cd /data/evidence3/bridge009 && for d in feat2 cache mel raw7 y65 raw65 confirm_ours; do ln -sfn /data/evidence/bridge009/$d $d; done && echo COPIED
