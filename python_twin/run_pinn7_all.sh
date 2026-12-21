#!/bin/bash
# Matched PINN comparison: 2 residual units x 3 seeds x 3 tries = 18 runs, 9 at a time.
cd "$(dirname "$0")"
PY="${PY:-.venv/bin/python}"; export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for c in causal100 causal100_fyscaled; do for s in 0 1 2; do for k in 0 1 2; do echo "$s $k $c"; done; done; done |
  xargs -P 9 -L 1 sh -c '"$0" run_pinn7.py 2.0 $1 $2 $3 > results_softpinn/pinn7_$3_s$1_try$2.log 2>&1' "$PY"
echo done > results_softpinn/pinn7_ALLDONE.txt
