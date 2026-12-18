#!/usr/bin/env bash
# Runs the tests and every experiment (paper configuration) from the repository root.
set -euo pipefail
python -m pytest -m "not market_data"
python -m exp.exp1 --full
for n in 2 3 4 5 6 7 8 9; do
  python -m exp.exp$n
done
