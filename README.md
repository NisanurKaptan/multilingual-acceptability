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

Train:

```bash
python main.py
```

Evaluate the saved model on the validation split:

```bash
python run_test.py --valid
```

## Results

Work in progress.

- Experiment report (Weights & Biases): TBD
