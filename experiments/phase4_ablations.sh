#!/usr/bin/env bash
# Phase 4: ablations of the final setting (word-level tokenizer with vocabulary
# 4000, BiLSTM with hidden 128 and 1 layer, dropout 0.3, lr 1e-3). Each
# setting removes one component, to show how much that component adds.
#
#   full                 the final setting, run again so this group is complete
#   no-class-weights     plain cross-entropy instead of inverse-frequency weights
#   no-language-token    no [EN]/[FR]/[DE] token in front of the sentence
#   bow                  bag of embeddings instead of the BiLSTM (no word order)
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
GROUP="p4-ablations"
FINAL=(--tokenizer-type word --vocab-size 4000 --architecture bilstm)

run() {  # run <name> <extra main.py arguments...>, later arguments override FINAL
  local name="$1"; shift
  for seed in 0 1 2; do
    "$PYTHON" main.py --seed "$seed" "${FINAL[@]}" "$@" \
      --group "$GROUP" --run-name "$name-s$seed" --output-dir "runs/$name-s$seed"
  done
}

run p4-full
run p4-no-class-weights --no-class-weights
run p4-no-language-token --no-language-token
run p4-bow --architecture bow

"$PYTHON" experiments/summarize.py --group "$GROUP"
