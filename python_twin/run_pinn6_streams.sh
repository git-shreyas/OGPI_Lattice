#!/bin/bash
# Round-3 review runs (rho = 2): force-unit closure seeds 1,2 and physics weights x10, x1000 (seed 0);
# force-unit true law (seed 2) with the data weight halved and doubled.
cd "$(dirname "$0")"
PY=".venv/bin/python"; export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
( $PY run_pinn4.py 2.0 1 causal100_fyscaled fyscaled_rho2_s1 > results_softpinn/pinn6_fuA.log 2>&1 ) &
( $PY run_pinn4.py 2.0 2 causal100_fyscaled fyscaled_rho2_s2 > results_softpinn/pinn6_fuB.log 2>&1 ) &
( $PY run_pinn4.py 2.0 0 causal10_fyscaled fyscaled10_rho2 > results_softpinn/pinn6_fu10.log 2>&1 ) &
( $PY run_pinn4.py 2.0 0 causal1000_fyscaled fyscaled1000_rho2 > results_softpinn/pinn6_fu1000.log 2>&1 ) &
( $PY run_pinn4.py 2.0 2 causal100_truelaw_data0.5_fyscaled truelaw_data0.5_fyscaled_rho2 > results_softpinn/pinn6_d05.log 2>&1 ) &
( $PY run_pinn4.py 2.0 2 causal100_truelaw_data2_fyscaled truelaw_data2_fyscaled_rho2 > results_softpinn/pinn6_d2.log 2>&1 ) &
wait
echo done > results_softpinn/pinn6_ALLDONE.txt
