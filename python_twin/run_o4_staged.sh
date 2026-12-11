#!/bin/bash
cd "$(dirname "$0")"; PY=".venv/bin/python"; export PYTHONNOUSERSITE=1
$PY run_o4_staged.py jointlin_st 2 0,1,2 4 > results_review/o4_jointlin_st.log 2>&1
until [ -f results_review/o4_perturblin_DONE.txt ]; do sleep 30; done
$PY run_o4_staged.py perturblin_st 2 0,1,2 4 > results_review/o4_perturblin_st.log 2>&1
echo done > results_review/o4_staged_DONE.txt
