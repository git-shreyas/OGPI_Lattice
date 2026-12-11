#!/bin/bash
# Round-2 review runs: force-unit true-law seeds 1,2 and fixed-epsilon causal runs (true law, seed 0)
cd "$(dirname "$0")"
PY=".venv/bin/python"; export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
( $PY run_pinn4.py 2.0 1 causal100_truelaw_fyscaled truelaw_fyscaled_rho2_s1 > results_softpinn/pinn5_fyA.log 2>&1 ) &
( $PY run_pinn4.py 2.0 2 causal100_truelaw_fyscaled truelaw_fyscaled_rho2_s2 > results_softpinn/pinn5_fyB.log 2>&1 ) &
( $PY run_pinn4.py 2.0 0 causal100_truelaw_eps0.1 truelaw_eps0.1_rho2 > results_softpinn/pinn5_eps01.log 2>&1 ) &
( $PY run_pinn4.py 2.0 0 causal100_truelaw_eps1 truelaw_eps1_rho2 > results_softpinn/pinn5_eps1.log 2>&1 ) &
wait
echo done > results_softpinn/pinn5_ALLDONE.txt
