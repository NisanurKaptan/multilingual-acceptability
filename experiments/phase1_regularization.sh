#!/usr/bin/env bash
# Phase 1: the BiLSTM overfits after a few epochs. Does regularization
# (dropout, weight decay, a smaller embedding table) raise validation F1?
#
# Every setting runs with 3 seeds: in phase 0 the seed alone moved the
# score by up to 0.035, so a one-seed screen could not rank the settings.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
GROUP="p1-regularization"

for dropout in 0.3 0.5; do
  for weight_decay in 0 0.01 0.1; do
    for embedding_dim in 64 128; do
      for seed in 0 1 2; do
        name="p1-d${dropout}-wd${weight_decay}-e${embedding_dim}-s${seed}"
        "$PYTHON" main.py --architecture bilstm --seed "$seed" \
          --dropout "$dropout" --weight-decay "$weight_decay" --embedding-dim "$embedding_dim" \
          --group "$GROUP" --run-name "$name" --output-dir "runs/$name"
      done
    done
  done
done

"$PYTHON" experiments/summarize.py --group "$GROUP"
