#!/usr/bin/env bash
# Phase 2: does the tokenizer matter? Word-level vs BPE at the same vocabulary
# size, then BPE at three vocabulary sizes. The model keeps the phase 1
# setting (dropout 0.3, weight decay 0, embedding 128), which is the default.
#
# A word-level vocabulary of 4000 maps 79% of German validation sentences to
# at least one [UNK]; BPE splits unseen words into known pieces instead.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
GROUP="p2-tokenizer"

for tokenizer in word-4000 bpe-2000 bpe-4000 bpe-8000; do
  type="${tokenizer%-*}"
  vocab_size="${tokenizer#*-}"
  for seed in 0 1 2; do
    name="p2-${tokenizer}-s${seed}"
    "$PYTHON" main.py --architecture bilstm --seed "$seed" \
      --tokenizer-type "$type" --vocab-size "$vocab_size" \
      --group "$GROUP" --run-name "$name" --output-dir "runs/$name"
  done
done

"$PYTHON" experiments/summarize.py --group "$GROUP"
