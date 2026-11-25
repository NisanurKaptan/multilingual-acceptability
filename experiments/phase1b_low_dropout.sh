#!/usr/bin/env bash
# Phase 1b: in phase 1, dropout 0.5 lost to 0.3 in all six paired settings.
# Does the trend continue below 0.3? Weight decay and embedding size stay at
# the phase 1 winner (0, 128). Same group as phase 1, so one summary shows all.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
GROUP="p1-regularization"

for dropout in 0.1 0.0; do
  for seed in 0 1 2; do
    name="p1-d${dropout}-wd0-e128-s${seed}"
    "$PYTHON" main.py --architecture bilstm --seed "$seed" \
      --dropout "$dropout" --weight-decay 0 --embedding-dim 128 \
      --group "$GROUP" --run-name "$name" --output-dir "runs/$name"
  done
done

"$PYTHON" experiments/summarize.py --group "$GROUP"
