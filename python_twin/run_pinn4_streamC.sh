#!/bin/bash
cd "$(dirname "$0")"
PY=".venv/bin/python"; export PYTHONNOUSERSITE=1
$PY run_pinn4.py 2.0 0 causal100_fyscaled fyscaled_rho2 > results_softpinn/pinn4_streamC.log 2>&1
$PY run_pinn4.py 2.0 0 causal100_truelaw_fyscaled truelaw_fyscaled_rho2 >> results_softpinn/pinn4_streamC.log 2>&1
echo done > results_softpinn/pinn4_C_DONE.txt
