"""Data loading, preprocessing and tokenization.

Dataset       reads a CSV and returns a DataLoader of (token ids, one-hot labels).
Preprocessor  turns DataFrame rows into fixed-length id arrays and one-hot labels.
Tokenizer     trainable BPE / word-level tokenizer with one token per language.

The Dataset interface is fixed: the evaluation script depends on it.
"""

from torch.utils.data import TensorDataset, DataLoader
import torch

from typing import Dict, List, Tuple
import json
import os
import warnings

import pandas as pd
import numpy as np
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import models, normalizers, pre_tokenizers, trainers

class Dataset:
    def __init__(self, path, preprocessor, batch_size, shuffle):
        self.path = path
        self.preprocessor = preprocessor
        self.batch_size = batch_size
        self.shuffle = shuffle

    def load_data(self):
        data = pd.read_csv(self.path)
        return data

    def prepare_data(self):
        data = self.load_data()
        X, y = self.preprocessor.apply_preprocess(data)

        dataset = TensorDataset(torch.Tensor(X), torch.Tensor(y))
        dataset = DataLoader(dataset, batch_size=self.batch_size, shuffle=self.shuffle)
        return dataset


class Preprocessor:
    def __init__(self, feature_columns: List, label_column: str, tokenizer, **kwargs):
        self.feature_columns = feature_columns
        self.label_column = label_column
        self.tokenizer = tokenizer.from_pretrained()
        self.num_classes = 2

        self.__dict__.update(kwargs)

    def apply_preprocess(self, data):
        X = self.select_features(data)
        X = self.preprocess_features(X)

        y = self.prepare_labels(data)

        return X, y

    def select_features(self, data: pd.DataFrame) -> np.ndarray:
        return data[self.feature_columns].values

    def preprocess_features(self, data: np.ndarray) -> np.ndarray:
        """Turn the (N, len(feature_columns)) array into token ids of shape (N, max_length).

        Only the ids are returned. The padding mask is `ids != 0`,
        so the model can rebuild it ([PAD] has id 0).
        """
        sentence_idx = self.feature_columns.index("sentence")
        language_idx = (self.feature_columns.index("language")
                        if "language" in self.feature_columns else None)

        ids = []
        for row in data:
            language = row[language_idx] if language_idx is not None else None
            ids.append(self.tokenizer.tokenize(row[sentence_idx], language)["input_ids"])

        # Dataset turns this into a float32 tensor. Ids stay exact,
        # because float32 holds every integer up to 2**24.
        return np.array(ids, dtype=np.int64)

    def prepare_labels(self, data: pd.DataFrame) -> np.ndarray:
        """Return one-hot labels of shape (N, num_classes).

        The evaluation script takes argmax over axis 1, so plain 0/1 labels would fail.
        """
        labels = data[self.label_column].to_numpy()
        valid = set(range(self.num_classes))
        unexpected = {int(label) for label in np.unique(labels)} - valid
        if unexpected:
            # Without this check, np.eye(2)[-1] would silently give [0, 1].
            raise ValueError(f"Labels must be in {sorted(valid)}, found {sorted(unexpected)}")

        return np.eye(self.num_classes, dtype=np.float32)[labels.astype(np.int64)]


class Tokenizer:
    """Subword (BPE) or word-level tokenizer, trained on the training sentences.

    Files in `pretrained_path`:
        tokenizer.json         vocabulary and merge rules (HF `tokenizers` format)
        tokenizer_config.json  settings this class needs at load time

    Token ids: [PAD] = 0, [UNK] = 1, then one token per language.
    """

    PAD_TOKEN = "[PAD]"
    UNK_TOKEN = "[UNK]"
    DEFAULT_LANGUAGE_TOKENS = {"english": "[EN]", "french": "[FR]", "german": "[DE]"}

    def __init__(self, pretrained_path: str = "./saved_objects/tokenizer",
                 model_type: str = "bpe", vocab_size: int = 4000,
                 min_frequency: int = 2, max_length: int = 64):
        if model_type not in ("bpe", "word"):
            raise ValueError(f"model_type must be 'bpe' or 'word', got {model_type!r}")

        self.pretrained_path = pretrained_path
        self.model_type = model_type
        self.target_vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.max_length = max_length
        self.language_tokens = dict(self.DEFAULT_LANGUAGE_TOKENS)

        # The underlying HF tokenizer. Set by train() or from_pretrained().
        self._tokenizer = None

    @property
    def special_tokens(self) -> List[str]:
        # The order fixes the ids: [PAD] = 0, [UNK] = 1, then the language tokens.
        return [self.PAD_TOKEN, self.UNK_TOKEN, *self.language_tokens.values()]

    @property
    def vocab_size(self) -> int:
        self._check_loaded()
        return self._tokenizer.get_vocab_size()

    @property
    def language_token_ids(self) -> Dict[str, int]:
        """Id of each language token, e.g. {"english": 2}. Used for per-language metrics."""
        self._check_loaded()
        return {language: self._tokenizer.token_to_id(token)
                for language, token in self.language_tokens.items()}

    def train(self, texts: List[str]):
        if self.model_type == "bpe":
            model = models.BPE(unk_token=self.UNK_TOKEN)
            trainer = trainers.BpeTrainer(vocab_size=self.target_vocab_size,
                                          min_frequency=self.min_frequency,
                                          special_tokens=self.special_tokens)
        else:
            model = models.WordLevel(unk_token=self.UNK_TOKEN)
            trainer = trainers.WordLevelTrainer(vocab_size=self.target_vocab_size,
                                                min_frequency=self.min_frequency,
                                                special_tokens=self.special_tokens)

        tokenizer = HFTokenizer(model)
        # NFC: one byte sequence for accented letters such as "é" and "ü".
        # No lowercasing: case is grammatical in German.
        tokenizer.normalizer = normalizers.NFC()
        # Split on whitespace and punctuation before the model sees the text.
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.train_from_iterator(texts, trainer=trainer)

        self._tokenizer = tokenizer
        self._set_fixed_length()
        self.save()
        return self

    def tokenize(self, text: str, language: str = None) -> Dict:
        self._check_loaded()
        language_token = self._language_token(language)
        if language_token is not None:
            text = f"{language_token} {text}"

        encoding = self._tokenizer.encode(text)
        return {"input_ids": encoding.ids, "attention_mask": encoding.attention_mask}

    def _language_token(self, language):
        """The token for a language name such as "english", or None.

        "English " and "english" give the same token. An unknown or missing
        language gives no token with a warning, so that one unexpected row in
        an evaluation file does not stop the whole evaluation.
        """
        if language is None or (isinstance(language, float) and np.isnan(language)):
            return None
        name = str(language).strip().lower()
        if name in self.language_tokens:
            return self.language_tokens[name]
        warnings.warn(f"Unknown language {language!r}, no language token added. "
                      f"Known: {sorted(self.language_tokens)}")
        return None

    def from_pretrained(self):
        tokenizer_file = os.path.join(self.pretrained_path, "tokenizer.json")
        config_file = os.path.join(self.pretrained_path, "tokenizer_config.json")
        if not (os.path.exists(tokenizer_file) and os.path.exists(config_file)):
            raise FileNotFoundError(f"No trained tokenizer in {self.pretrained_path}. "
                                    "Call Tokenizer.train() first.")

        # The saved config wins over the constructor arguments,
        # so a loaded tokenizer always behaves like the one that was trained.
        with open(config_file, encoding="utf-8") as f:
            config = json.load(f)
        self.model_type = config["model_type"]
        self.min_frequency = config["min_frequency"]
        self.max_length = config["max_length"]
        self.language_tokens = config["language_tokens"]

        self._tokenizer = HFTokenizer.from_file(tokenizer_file)
        self._set_fixed_length()
        return self

    def save(self):
        self._check_loaded()
        os.makedirs(self.pretrained_path, exist_ok=True)
        self._tokenizer.save(os.path.join(self.pretrained_path, "tokenizer.json"))

        config = {
            "model_type": self.model_type,
            "vocab_size": self.vocab_size,
            "min_frequency": self.min_frequency,
            "max_length": self.max_length,
            "pad_token": self.PAD_TOKEN,
            "unk_token": self.UNK_TOKEN,
            "language_tokens": self.language_tokens,
        }
        with open(os.path.join(self.pretrained_path, "tokenizer_config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    def _set_fixed_length(self):
        # Every output has exactly max_length ids, so sentences stack into one tensor.
        pad_id = self._tokenizer.token_to_id(self.PAD_TOKEN)
        self._tokenizer.enable_truncation(max_length=self.max_length)
        self._tokenizer.enable_padding(pad_id=pad_id, pad_token=self.PAD_TOKEN,
                                       length=self.max_length)

    def _check_loaded(self):
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer is not loaded. Call train() or from_pretrained() first.")
