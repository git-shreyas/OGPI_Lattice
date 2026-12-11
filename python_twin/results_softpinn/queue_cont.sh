#!/bin/zsh
cd "$(dirname "$0")/.."
until grep -q "RESULT\|Traceback" results_softpinn/pinn_warm_adam.log 2>/dev/null; do sleep 60; done
XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python pinn_warm_cont.py 4 > results_softpinn/pinn_warm_lbfgs_cont.log 2>&1
