#!/usr/bin/env bash
# Phase 0: does word order matter (bag-of-embeddings vs BiLSTM),
# and how much does the score move between seeds?
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
GROUP="p0-baseline"

for architecture in bow bilstm; do
  for seed in 0 1 2; do
    name="p0-${architecture}-s${seed}"
    "$PYTHON" main.py --architecture "$architecture" --seed "$seed" \
      --group "$GROUP" --run-name "$name" --output-dir "runs/$name"
  done
done

"$PYTHON" experiments/summarize.py --group "$GROUP"
