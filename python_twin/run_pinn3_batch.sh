#!/bin/bash
# Launch the adaptive-loss PINN runs in parallel (bash, not zsh, so that word splitting works).
PY="$1"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for job in "0 lra lra_s0" "1 lra lra_s1" "2 lra lra_s2" "0 gradnorm gn_s0" "1 gradnorm gn_s1" "2 gradnorm gn_s2" "0 lra_truelaw lra_truelaw_s0" "0 causal100 repro_causal100_s0"; do
  set -- $job
  "$PY" run_pinn3.py 2.0 $1 20000 5000 $2 $3 > results_softpinn/pinn3_$3.log 2>&1 &
done
wait
grep -h "RESULT" results_softpinn/pinn3_*.log
