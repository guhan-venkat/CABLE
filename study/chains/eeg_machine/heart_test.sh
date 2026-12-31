cd /data/code/release; export MODEL=/data/code/model24 EVIDENCE=/data/evidence
while pgrep -x python -a | grep -q test_live.py; do sleep 3; done
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PROCS=4 /data/env/bin/python -u export_weights.py nb_held held5 tv /data/out/weights_nb17_heart.npz /data/out/g/held
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /data/env/bin/python -u test_live.py /data/out/weights_nb17_heart.npz /data/out/g/held/held5.npz ens /data/evidence/neurobolt_data/EEG 2.1 /data/evidence/bridge009/heart/nb
