#!/bin/zsh
# Trimmed resume (user decision 11 Dec: finish analyses 1-2 and freeze): dt/4 tower map and eps 5e-5 tower marginal dropped.
B="$(cd "$(dirname "$0")/../.." && pwd)"; PY="$B/python_twin/.venv/bin/python"; LOG="$B/python_twin/results_review/rate_queue.log"
echo "tw_eps2.5e-4 run_dt_half.py theoryB lattice 0.25 done $(date +%T)" >> "$LOG"
cd "$B/tw_eps2.5e-4"
for p in "theoryB tower" "map lattice"; do a=(${=p}); PART=$a[1] STRUCT=$a[2] DTFAC=0.25 NPROC=5 "$PY" run_dt_half.py > results_review/run_dt_half_$a[1]_$a[2]_f0.25.log 2>&1; echo "tw_eps2.5e-4 run_dt_half.py $a[1] $a[2] 0.25 done $(date +%T)" >> "$LOG"; done
echo "B ALLDONE $(date +%T)" >> "$LOG"
