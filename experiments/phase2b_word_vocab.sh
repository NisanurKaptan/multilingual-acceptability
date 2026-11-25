#!/usr/bin/env bash
# Phase 2b: word-level beat BPE in phase 2. Does the word vocabulary size
# matter? A smaller vocabulary maps more rare words to [UNK]; if the score
# holds, [UNK] may act as useful abstraction rather than lost information.
# Same group as phase 2, so one summary shows all tokenizers.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
GROUP="p2-tokenizer"

for vocab_size in 2000 8000; do
  for seed in 0 1 2; do
    name="p2-word-${vocab_size}-s${seed}"
    "$PYTHON" main.py --architecture bilstm --seed "$seed" \
      --tokenizer-type word --vocab-size "$vocab_size" \
      --group "$GROUP" --run-name "$name" --output-dir "runs/$name"
  done
done

"$PYTHON" experiments/summarize.py --group "$GROUP"
