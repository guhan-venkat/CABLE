#!/bin/bash
cd /data/evidence/bridge009 && rsync -a --exclude="*.tmp*" feat2 cache mel raw7 y65 raw65 confirm_ours /shuttle/evidence/bridge009/ && rsync -a /data/evidence/ucl /shuttle/evidence/bridge009/ --exclude logs --exclude code && echo COPIED
