#!/bin/zsh
# Mock-review analyses: (A) dt/2 at fixed rate scale eps/dt (eps 5e-4); (B) exact-sign marginal slopes + FD-step check,
# exact-sign dt/2, default-eps marginal; then dt/4 at fixed rate scale (eps 2.5e-4).
B="$(cd "$(dirname "$0")/../.." && pwd)"; PY="$B/python_twin/.venv/bin/python"; LOG="$B/python_twin/results_review/rate_queue.log"
run() { local dir=$1 script=$2 part=$3 st=$4 fac=$5; cd "$B/$dir"; PART=$part STRUCT=$st DTFAC=$fac NPROC=5 "$PY" $script > results_review/${script%.py}_${part}_${st}_f${fac}.log 2>&1; echo "$dir $script $part $st $fac done $(date +%T)" >> "$LOG"; }
qA() { for s in "theoryB lattice" "theoryB tower" "map lattice" "towermap lattice" "lintest lattice" "lintest tower"; do a=(${=s}); run tw_eps5e-4 run_dt_half.py $a[1] $a[2] 0.5; done; echo "A ALLDONE $(date +%T)" >> "$LOG"; }
qB() { for s in "lattice 1" "tower 1" "lattice 0.5" "tower 0.5"; do a=(${=s}); run tw_eps1e-6 run_marginal.py x $a[1] $a[2]; done
       run tw_eps1e-6 run_dt_half.py theoryB lattice 0.5; run tw_eps1e-6 run_dt_half.py theoryB tower 0.5
       run python_twin run_marginal.py x lattice 1; run python_twin run_marginal.py x tower 1
       for s in "theoryB lattice" "theoryB tower" "map lattice" "towermap lattice"; do a=(${=s}); run tw_eps2.5e-4 run_dt_half.py $a[1] $a[2] 0.25; done
       echo "B ALLDONE $(date +%T)" >> "$LOG"; }
echo "start $(date +%T)" > "$LOG"
qA & qB & wait
