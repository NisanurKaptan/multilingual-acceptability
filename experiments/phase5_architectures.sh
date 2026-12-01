#!/usr/bin/env bash
# Phase 5: other architectures from the course, in the final setting
# (word-level tokenizer with vocabulary 4000, dropout 0.3, lr 1e-3).
#
#   bilstm       the final model, run again so this group is complete
#   bigru        GRU instead of LSTM: fewer gates, fewer parameters
#   cnn          1D convolutions over word 2/3/4-grams, no recurrence
#   transformer  self-attention with learned positions, trained from scratch;
#                also at lr 3e-4, since transformers often need a smaller rate
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
GROUP="p5-architectures"
FINAL=(--tokenizer-type word --vocab-size 4000)

run() {  # run <name> <extra main.py arguments...>
  local name="$1"; shift
  for seed in 0 1 2; do
    "$PYTHON" main.py --seed "$seed" "${FINAL[@]}" "$@" \
      --group "$GROUP" --run-name "$name-s$seed" --output-dir "runs/$name-s$seed"
  done
}

run p5-bilstm --architecture bilstm
run p5-bigru --architecture bigru
run p5-cnn --architecture cnn
run p5-transformer-lr1e-3 --architecture transformer --lr 1e-3
run p5-transformer-lr3e-4 --architecture transformer --lr 3e-4

"$PYTHON" experiments/summarize.py --group "$GROUP"
