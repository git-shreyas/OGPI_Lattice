#!/bin/bash
# Two streams of three adaptive-loss PINN runs each; survives session end (nohup) and system sleep (caffeinate).
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1
PY=.venv/bin/python
stream() { for job in "$@"; do set -- $job; "$PY" run_pinn3.py 2.0 $1 20000 5000 $2 $3 > results_softpinn/pinn3_$3.log 2>&1; done; }
stream "0 lra lra_s0" "1 lra lra_s1" "2 lra lra_s2" &
stream "0 gradnorm gn_s0" "0 lra_truelaw lra_truelaw_s0" "0 causal100 repro_causal100_s0" &
wait
echo ALLDONE > results_softpinn/pinn3_ALLDONE.txt
