#!/bin/zsh
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
for s in laws start1 ridge; do .venv/bin/python run_closure_more.py $s > results_review/closure_${s}.stdout 2>&1; done
echo QUEUE_DONE > results_review/closure_more_DONE.txt
