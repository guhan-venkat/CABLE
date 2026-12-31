#!/bin/bash
# UnEBOLT on ds000116 (Part K, P0b), its folds given as arguments; same code, seed and settings as on the other sets
[ -e /data/arr/c4 ] || ln -s /data/arr116/c4 /data/arr/c4
cd /data/code/gpu; ./queue.sh c4 "$@"
