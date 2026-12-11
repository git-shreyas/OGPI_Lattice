#!/bin/zsh
cd "$(dirname "$0")/.."
until grep -q ALLDONE results_review/profile_cov.log 2>/dev/null; do sleep 60; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
caffeinate -i .venv/bin/python run_laplace_cal.py 25 > results_review/laplace_cal.log 2>&1
