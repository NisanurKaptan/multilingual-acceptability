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
model.py               Model
trainer_utils.py       Trainer (training loop, W&B logging)
main.py                training entry point
run_test.py            evaluation on the validation or test split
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

Train with the default configuration. The tokenizer and the model go to
`saved_objects/`:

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
`model.py`. `main.py` checks this after saving and prints a warning if not.

Evaluate the saved model on the validation split (the script uses CUDA):

```bash
python run_test.py --valid
```

## Results

Work in progress.

- Experiment report (Weights & Biases): TBD
