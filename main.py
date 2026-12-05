"""Train a tokenizer and a classifier, log the run to W&B, and save both.

Each run writes <output-dir>/tokenizer/ and <output-dir>/model.pt, so a model
always sits next to the tokenizer it was trained with.

Examples:
    python main.py                                        # one ensemble member, saves to runs/default/
    python main.py --architecture bow --run-name bow --output-dir runs/bow
    python main.py --architecture transformer --lr 3e-4 --run-name tf --output-dir runs/tf
    python main.py --dropout 0.5 --weight-decay 0.01 --run-name reg --output-dir runs/reg
"""

import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch

from data_utils import Dataset, Preprocessor, Tokenizer
from model import ARCHITECTURES, DEFAULT_CONFIG, Model, default_device
from trainer_utils import Trainer

FEATURES = ["language", "sentence"]
LABEL = "label"
NUM_CLASSES = 2
RESULTS_LOG = "./runs/results.jsonl"  # one line per run, read by experiments/summarize.py


def parse_args():
    parser = argparse.ArgumentParser(description="Train a linguistic acceptability classifier.")

    group = parser.add_argument_group("data and output")
    group.add_argument("--train-path", default="./data/train.csv")
    group.add_argument("--valid-path", default="./data/validation.csv")
    # Not saved_objects/: that folder holds the submitted ensemble, and one run is one member.
    group.add_argument("--output-dir", default="./runs/default",
                       help="tokenizer/ and model.pt are written here")

    group = parser.add_argument_group("tokenizer")
    group.add_argument("--tokenizer-type", choices=["bpe", "word"], default="word",
                       help="word-level beat BPE in the experiments, see experiments/phase2_tokenizer.sh")
    group.add_argument("--vocab-size", type=int, default=4000)
    group.add_argument("--min-frequency", type=int, default=2)
    group.add_argument("--max-length", type=int, default=64)
    group.add_argument("--language-token", action=argparse.BooleanOptionalAction, default=True,
                       help="prepend a language token (--no-language-token is for ablation only: "
                            "the evaluation script always passes the language column)")

    group = parser.add_argument_group("model (defaults come from DEFAULT_CONFIG in model.py)")
    group.add_argument("--architecture", choices=ARCHITECTURES, default=DEFAULT_CONFIG["architecture"])
    group.add_argument("--embedding-dim", type=int, default=DEFAULT_CONFIG["embedding_dim"])
    group.add_argument("--hidden-dim", type=int, default=DEFAULT_CONFIG["hidden_dim"],
                       help="RNN state per direction, CNN filters per kernel size, Transformer feed-forward width")
    group.add_argument("--num-layers", type=int, default=DEFAULT_CONFIG["num_layers"])
    group.add_argument("--dropout", type=float, default=DEFAULT_CONFIG["dropout"])
    group.add_argument("--num-heads", type=int, default=DEFAULT_CONFIG["num_heads"], help="Transformer only")
    # Not the DEFAULT_CONFIG value: each run trains one member, and
    # experiments/build_ensemble.py joins finished runs into the ensemble.
    group.add_argument("--ensemble-size", type=int, default=1,
                       help="members trained jointly (default 1; see experiments/build_ensemble.py)")

    group = parser.add_argument_group("training")
    group.add_argument("--epochs", type=int, default=100)
    group.add_argument("--batch-size", type=int, default=32)
    group.add_argument("--lr", type=float, default=1e-3)
    group.add_argument("--weight-decay", type=float, default=0.0)
    group.add_argument("--patience", type=int, default=5, help="0 turns early stopping off")
    group.add_argument("--grad-clip", type=float, default=1.0, help="0 turns clipping off")
    group.add_argument("--class-weights", action=argparse.BooleanOptionalAction, default=True,
                       help="weight the loss by inverse class frequency (--no-class-weights turns it off)")
    group.add_argument("--seed", type=int, default=0)

    group = parser.add_argument_group("weights & biases")
    group.add_argument("--project", default="multilingual-acceptability")
    group.add_argument("--run-name", default=None)
    group.add_argument("--group", default=None, help="groups runs, e.g. one group per experiment phase")
    group.add_argument("--tags", nargs="*", default=None)
    return parser.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA / MPS and the DataLoader shuffle


def inverse_frequency_weights(dataloader) -> torch.Tensor:
    """N / (num_classes * count_c): the rarer class gets the larger weight."""
    counts = torch.bincount(dataloader.dataset.tensors[1].argmax(dim=1), minlength=NUM_CLASSES)
    return counts.sum() / (NUM_CLASSES * counts.float())


def check_loadable(tokenizer_path: str, model_path: str):
    """Load the saved files like the evaluation script does: no hyperparameters, only defaults."""
    vocab_size = Tokenizer(pretrained_path=tokenizer_path).from_pretrained().vocab_size
    try:
        Model(input_dim=vocab_size, output_dim=NUM_CLASSES, device="cpu", pretrained_path=model_path)
        print(f"Loads with DEFAULT_CONFIG: {model_path}")
    except RuntimeError:
        print(f"WARNING: {model_path} does not load with DEFAULT_CONFIG in model.py. "
              "run_test.py would fail. A single run is one ensemble member: join runs with "
              "experiments/build_ensemble.py, or copy this run's settings into DEFAULT_CONFIG.")


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = default_device()
    tokenizer_path = os.path.join(args.output_dir, "tokenizer")
    model_path = os.path.join(args.output_dir, "model.pt")

    # 1) Tokenizer: trained on the training sentences only, so validation stays unseen.
    train_sentences = pd.read_csv(args.train_path)["sentence"].tolist()
    Tokenizer(tokenizer_path, model_type=args.tokenizer_type, vocab_size=args.vocab_size,
              min_frequency=args.min_frequency, max_length=args.max_length).train(train_sentences)

    # 2) Data: the same calls as the evaluation script.
    tokenizer = Tokenizer(pretrained_path=tokenizer_path)
    features = FEATURES if args.language_token else [f for f in FEATURES if f != "language"]
    preprocessor = Preprocessor(feature_columns=features, label_column=LABEL, tokenizer=tokenizer)
    training_dataset = Dataset(args.train_path, preprocessor, batch_size=args.batch_size, shuffle=True)
    training_dataset = training_dataset.prepare_data()
    # Batch size 32 and no shuffle, as in the evaluation script, so the logged
    # f1_macro_batch_avg is the number the evaluation script would print.
    validation_dataset = Dataset(args.valid_path, preprocessor, batch_size=32, shuffle=False)
    validation_dataset = validation_dataset.prepare_data()

    # 3) Model, loss and optimizer.
    model_config = {key: getattr(args, key) for key in DEFAULT_CONFIG}
    model = Model(input_dim=tokenizer.vocab_size, output_dim=NUM_CLASSES, device=device, **model_config)

    weight = inverse_frequency_weights(training_dataset).to(device) if args.class_weights else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # 4) Training. Everything in `config` is stored with the W&B run.
    config = {**vars(args), "device": device, "vocab_size_actual": tokenizer.vocab_size,
              "n_parameters": sum(p.numel() for p in model.parameters())}
    trainer = Trainer(model, optimizer, loss_fn, args.project, device=device,
                      patience=args.patience if args.patience > 0 else None,
                      grad_clip=args.grad_clip if args.grad_clip > 0 else None,
                      config=config, run_name=args.run_name, group=args.group, tags=args.tags,
                      # Per-language metrics read the language token, so they need one.
                      language_token_ids=tokenizer.language_token_ids if args.language_token else {})
    best = trainer.train(training_dataset, validation_dataset, epochs=args.epochs)

    # 5) The trainer restored the best epoch; save it and check that it loads.
    model.save(model_path)
    check_loadable(tokenizer_path, model_path)

    # 6) A local record of the run, for summaries without the W&B API.
    os.makedirs(os.path.dirname(RESULTS_LOG), exist_ok=True)
    with open(RESULTS_LOG, "a", encoding="utf-8") as f:
        record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "wandb_run_id": trainer.run_id,
                  "config": config, "best": best}
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
