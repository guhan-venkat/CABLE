cd /data/code/release; export MODEL=/data/code/model24 EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 EEG2=/data/eeg116/final
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PROCS=1 /data/env/bin/python -u export_gaps.py "ZS:nb+rest>ucl" ucl tv /data/out/weights_gaps_test.npz "{\"g\": 0.0, \"lam\": 1000.0, \"h\": 100.0}" m01
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /data/env/bin/python -u test_gaps.py /data/out/weights_gaps_test.npz /data/out/zs_check/ucl_gap_m01.npz fin /data/evidence/ucl/eeg26 /data/evidence/ucl/cache3 /data/ev_k2/bridge009/heart/ucl 2.16
