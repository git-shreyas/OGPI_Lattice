#!/bin/zsh
cd "$(dirname "$0")/.."
for spec in "theoryB lattice" "theoryB tower" "map lattice" "towermap lattice" "lintest lattice" "lintest tower"; do
  a=(${=spec}); PART=$a[1] STRUCT=$a[2] DTFAC=0.5 NPROC=8 .venv/bin/python run_dt_half.py > results_review/dthalf_$a[1]_$a[2].log 2>&1
  echo "$spec done $(date +%T)" >> results_review/dthalf_queue.log
done
echo ALLDONE >> results_review/dthalf_queue.log
