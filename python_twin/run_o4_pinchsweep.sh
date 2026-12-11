#!/bin/bash
# Round-2 review: milder pinching (zeta = 0.1, 0.3), closure only, rho = 2, three realisations
cd "$(dirname "$0")"; PY=".venv/bin/python"; export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
ZETA=0.1 METHODS=nn,oracle $PY run_o4_review.py pinch 2 0,1,2 3 > results_review/o4_pinch_z0.1.log 2>&1
ZETA=0.3 METHODS=nn,oracle $PY run_o4_review.py pinch 2 0,1,2 3 > results_review/o4_pinch_z0.3.log 2>&1
echo done > results_review/o4_pinchsweep_DONE.txt
