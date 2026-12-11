#!/bin/bash
cd "$(dirname "$0")"
PY=".venv/bin/python"; export PYTHONNOUSERSITE=1
( $PY run_pinn4.py 2.0 0,1 causal100_truelaw truelaw_rho2_a > results_softpinn/pinn4_streamA.log 2>&1 ) &
( $PY run_pinn4.py 2.0 2 causal100_truelaw truelaw_rho2_b > results_softpinn/pinn4_streamB.log 2>&1 ; \
  $PY run_pinn4.py 5.0 0 causal100 causal_rho5 >> results_softpinn/pinn4_streamB.log 2>&1 ) &
wait
echo done > results_softpinn/pinn4_ALLDONE.txt
