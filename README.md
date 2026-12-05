# Multilingual Linguistic Acceptability

A neural network that predicts whether a sentence is grammatically and
linguistically acceptable. The data covers English, French and German.

- Label `1`: acceptable sentence
- Label `0`: unacceptable sentence
- Metric: macro F1

## Data

| Split      | English (0 / 1) | French (0 / 1) | German (0 / 1) | Total |
|------------|-----------------|----------------|----------------|-------|
| train      | 2176 / 5085     | 181 / 963      | 198 / 629      | 9232  |
| validation | 271 / 638       | 21 / 128       | 19 / 77        | 1154  |

The data files are not included in this repository. Put `train.csv` and
`validation.csv` in `data/`. Each file has the columns
`language, sentence, label`.

## Project structure

```
data/                  train.csv, validation.csv (not tracked)
saved_objects/
  tokenizer/           tokenizer.json, tokenizer_config.json
  model.pt             trained weights
data_utils.py          Dataset, Preprocessor, Tokenizer
model.py               Model: BiLSTM (default), BiGRU, CNN, Transformer, bag of embeddings
trainer_utils.py       Trainer (training loop, W&B logging)
main.py                training entry point
run_test.py            evaluation on the validation or test split
experiments/           one script per experiment, summarize.py for result tables
docs/                  experiment report
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Log in to Weights & Biases once:

```bash
wandb login
```

Train one ensemble member with the default configuration. The tokenizer
and the model go to `runs/default/`:

```bash
python main.py
```

Run an experiment in its own folder (`runs/` is not tracked):

```bash
python main.py --architecture bow --run-name bow --output-dir runs/bow
```

All options:

```bash
python main.py --help
```

The evaluation script builds the model without hyperparameters. A model in
`saved_objects/` must therefore use the values in `DEFAULT_CONFIG` in
`model.py`, which describe an ensemble of 12 members. A single run does not
load with them, and `main.py` says so after saving. Finished runs (all trained
with the same tokenizer) are joined into `saved_objects/model.pt` with
`experiments/build_ensemble.py`.

Evaluate the saved model on the validation split (the script uses CUDA):

```bash
python run_test.py --valid
```

Rerun an experiment and print its results table (each run is logged to W&B
and appended to `runs/results.jsonl`):

```bash
./experiments/phase2_tokenizer.sh
python experiments/summarize.py --group p2-tokenizer
```

## Results

The final model is an ensemble of 12 bidirectional LSTMs (same settings,
different seeds) that averages their class probabilities. Each member uses a
word-level tokenizer (vocabulary 4000) and is trained with class-weighted
cross-entropy and early stopping on validation macro F1.

| | validation macro F1 |
|---|---|
| submitted ensemble of 12 runs | 0.6116 |
| single run, mean ± std of 12 runs | 0.5974 ± 0.0068 |

What mattered most, from 117 runs with three seeds per setting:

- A word-level tokenizer beat BPE by about 0.02. Rare words mapped to
  `[UNK]` seem to help rather than hurt.
- Word order matters a little: the BiLSTM beat an order-blind bag of
  embeddings by about 0.01, in two separate experiments.
- Regularization, model size, a second layer, GRU or CNN instead of LSTM:
  no gain beyond seed noise. A Transformer trained from scratch fell behind.

Full write-up with all tables: [docs/experiment-report.md](docs/experiment-report.md).

- Training curves and runs (Weights & Biases): TBD
