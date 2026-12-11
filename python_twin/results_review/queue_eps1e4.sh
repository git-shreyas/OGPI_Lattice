#!/bin/zsh
B="$(cd "$(dirname "$0")/../.." && pwd)"; PY="$B/python_twin/.venv/bin/python"; LOG="$B/python_twin/results_review/rate_queue.log"
run() { local dir=$1 script=$2 part=$3 st=$4 fac=$5; cd "$B/$dir"; PART=$part STRUCT=$st DTFAC=$fac NPROC=3 "$PY" $script > results_review/${script%.py}_${part}_${st}_f${fac}.log 2>&1; echo "$dir $script $part $st $fac done $(date +%T)" >> "$LOG"; }
run tw_eps1e-4 run_marginal.py x lattice 1; run tw_eps1e-4 run_marginal.py x tower 1
run tw_eps1e-4 run_dt_half.py theoryB lattice 1; run tw_eps1e-4 run_dt_half.py theoryB tower 1
run tw_eps5e-5 run_marginal.py x lattice 0.5; run tw_eps5e-5 run_marginal.py x tower 0.5
echo "C ALLDONE $(date +%T)" >> "$LOG"
