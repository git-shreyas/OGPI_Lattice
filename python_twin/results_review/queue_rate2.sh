#!/bin/zsh
# Resume of queue_rate.sh / queue_eps1e4.sh after the session ended (runs completed before 17:08 are kept).
B="$(cd "$(dirname "$0")/../.." && pwd)"; PY="$B/python_twin/.venv/bin/python"; LOG="$B/python_twin/results_review/rate_queue.log"
run() { local dir=$1 script=$2 part=$3 st=$4 fac=$5; cd "$B/$dir"; PART=$part STRUCT=$st DTFAC=$fac NPROC=5 "$PY" $script > results_review/${script%.py}_${part}_${st}_f${fac}.log 2>&1; echo "$dir $script $part $st $fac done $(date +%T)" >> "$LOG"; }
qA() { run tw_eps5e-4 run_dt_half.py lintest lattice 0.5; run tw_eps5e-4 run_dt_half.py lintest tower 0.5; echo "A ALLDONE $(date +%T)" >> "$LOG"; }
qB() { run python_twin run_marginal.py x tower 1
       for s in "theoryB lattice" "theoryB tower" "map lattice" "towermap lattice"; do a=(${=s}); run tw_eps2.5e-4 run_dt_half.py $a[1] $a[2] 0.25; done
       run tw_eps5e-5 run_marginal.py x tower 0.5
       echo "B ALLDONE $(date +%T)" >> "$LOG"; }
echo "resume $(date +%T)" >> "$LOG"
qA & qB & wait
