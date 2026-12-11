#!/bin/sh
# Recreate the smoothing-width copies of python_twin/ used by the rate-scale and marginal-bound study.
# Each copy differs from python_twin/ only in EPS_S (og_core.py, og_het.py, og_nn.py). Stored results are not touched.
set -e
cd "$(dirname "$0")"
for e in 5e-4 2.5e-4 1e-4 5e-5 1e-6; do
  d="tw_eps$e"; mkdir -p "$d/results_review" "$d/results_theory"
  cp python_twin/*.py python_twin/e1_F.npy "$d/"
  for f in og_core.py og_het.py og_nn.py; do
    sed "s/^EPS_S = 1e-3 /EPS_S = $e /" "python_twin/$f" > "$d/$f"
    grep -q "^EPS_S = $e " "$d/$f" || { echo "EPS_S not set in $d/$f"; exit 1; }
  done
  echo "$d ready"
done
