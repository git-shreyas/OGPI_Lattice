#!/bin/bash
cd "$(dirname "$0")"; PY=".venv/bin/python"; export PYTHONNOUSERSITE=1
$PY run_o4_review.py pinch 2,5 0,1,2 4 > results_review/o4_pinch.log 2>&1
$PY run_o4_review.py perturb 2 0,1,2 4 > results_review/o4_perturb.log 2>&1
$PY run_o4_review.py jointlin 2 0,1,2 4 > results_review/o4_jointlin.log 2>&1
echo done > results_review/o4_ALLDONE.txt
