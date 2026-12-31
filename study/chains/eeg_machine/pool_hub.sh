cd /data/code/release; export MODEL=/data/code/model24 EVIDENCE=/data/ev_k2 FOLDS=/data/folds2 EEG2=/data/eeg116/final OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4; P="/data/env/bin/python -u"; W=/data/out/pool; mkdir -p $W
$P pool.py cov $W/covA nb+rest 5; $P pool.py cov $W/covB ucl+odd 5; $P pool.py cov $W/covD dg 4
$P pool.py pca $W/pcaA $W/covA; $P pool.py sums $W/testA nb+rest 5 $W/pcaA; $P pool.py solve $W/test_nb_rest.npz $W/pcaA 1000 0 $W/testA; echo POOL_TEST_READY
