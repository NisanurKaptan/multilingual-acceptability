#!/usr/bin/env bash
# Phase 3: capacity and learning rate, with the phase 2 tokenizer (word-level,
# vocabulary 4000) and the phase 1 regularization (dropout 0.3, the default).
#
# In phase 1 a smaller embedding hurt in 5 of 6 paired settings, so the model
# may be short of capacity. Part A varies the LSTM size; part B varies the
# learning rate at the default size (lr 1e-3 comes from part A).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
GROUP="p3-capacity-lr"
TOKENIZER=(--tokenizer-type word --vocab-size 4000)

run() {  # run <name> <extra main.py arguments...>
  local name="$1"; shift
  for seed in 0 1 2; do
    "$PYTHON" main.py --architecture bilstm --seed "$seed" "${TOKENIZER[@]}" "$@" \
      --group "$GROUP" --run-name "$name-s$seed" --output-dir "runs/$name-s$seed"
  done
}

# Part A: hidden size x number of LSTM layers (with 2 layers, dropout 0.3 also applies between them)
for hidden_dim in 64 128 256; do
  for num_layers in 1 2; do
    run "p3-h${hidden_dim}-l${num_layers}-lr1e-3" --hidden-dim "$hidden_dim" --num-layers "$num_layers" --lr 1e-3
  done
done

# Part B: learning rate at hidden 128, 1 layer
for lr in 3e-4 3e-3; do
  run "p3-h128-l1-lr${lr}" --hidden-dim 128 --num-layers 1 --lr "$lr"
done

"$PYTHON" experiments/summarize.py --group "$GROUP"
