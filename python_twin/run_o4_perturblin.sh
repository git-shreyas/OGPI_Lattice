#!/bin/bash
cd "$(dirname "$0")"; PY=".venv/bin/python"; export PYTHONNOUSERSITE=1
until [ -f results_review/o4_ALLDONE.txt ]; do sleep 30; done
$PY run_o4_perturblin.py perturblin 2 0,1,2 4 > results_review/o4_perturblin.log 2>&1
echo done > results_review/o4_perturblin_DONE.txt
