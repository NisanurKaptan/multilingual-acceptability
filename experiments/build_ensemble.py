"""Join finished training runs into one ensemble model file.

Every member must use the tokenizer in --tokenizer (checked by file hash) and
the member settings in DEFAULT_CONFIG; their number must equal
DEFAULT_CONFIG["ensemble_size"], so that the evaluation script can load the
result with defaults only.

    python experiments/build_ensemble.py runs/p4-full-s0 runs/p4-full-s1 ... --out saved_objects/model.pt
"""

import argparse
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils import Tokenizer  # noqa: E402
from model import DEFAULT_CONFIG, Model  # noqa: E402


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="run folders, each with model.pt and tokenizer/")
    parser.add_argument("--tokenizer", default="saved_objects/tokenizer")
    parser.add_argument("--out", default="saved_objects/model.pt")
    args = parser.parse_args()

    size = DEFAULT_CONFIG["ensemble_size"]
    if len(args.runs) != size:
        sys.exit(f"DEFAULT_CONFIG has ensemble_size {size}, got {len(args.runs)} runs")

    reference = file_hash(os.path.join(args.tokenizer, "tokenizer.json"))
    for run in args.runs:
        if file_hash(os.path.join(run, "tokenizer", "tokenizer.json")) != reference:
            sys.exit(f"{run} was trained with a different tokenizer than {args.tokenizer}")

    vocab_size = Tokenizer(pretrained_path=args.tokenizer).from_pretrained().vocab_size
    ensemble = Model(vocab_size, 2, device="cpu")
    for member, run in zip(ensemble.members, args.runs):
        # strict loading: a member trained with other settings fails here
        member.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location="cpu", weights_only=True))
    ensemble.save(args.out)

    # Load the file the way the evaluation script does: defaults only.
    Model(vocab_size, 2, device="cpu", pretrained_path=args.out)
    print(f"saved {size} members to {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB); loads with DEFAULT_CONFIG")


if __name__ == "__main__":
    main()
