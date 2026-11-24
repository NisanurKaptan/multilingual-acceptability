"""Sentence classifier for linguistic acceptability.

Two architectures share one class:
    "bilstm"  embedding -> BiLSTM -> masked max-pooling -> linear   (main model)
    "bow"     embedding -> masked mean-pooling -> MLP                (order-blind baseline)

The evaluation script builds the model with only input_dim, output_dim, device
and pretrained_path. So the hyperparameters of the submitted model must be the
defaults in DEFAULT_CONFIG, or the saved weights will not fit.
"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD_ID = 0  # Tokenizer puts [PAD] at id 0

DEFAULT_CONFIG = {
    "architecture": "bilstm",
    "embedding_dim": 128,
    "hidden_dim": 128,
    "num_layers": 1,
    "dropout": 0.3,
}


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Model(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, pretrained_path: str = None, **kwargs):
        super(Model, self).__init__()

        self.pretrained_path = pretrained_path
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.device = kwargs.pop("device", None) or default_device()
        # Defaults first, so that kwargs override only what they name.
        self.__dict__.update(DEFAULT_CONFIG)
        self.__dict__.update(kwargs)

        if self.architecture not in ("bilstm", "bow"):
            raise ValueError(f"architecture must be 'bilstm' or 'bow', got {self.architecture!r}")

        # Initialize self.model object
        self.init_model()

        # Load model if pretrained model is available.
        # map_location="cpu": weights saved on one device (mps, cuda) load on any other.
        if pretrained_path is not None:
            state_dict = torch.load(self.pretrained_path, map_location="cpu", weights_only=True)
            self.load_state_dict(state_dict)
            # The evaluation script never calls model.eval(). Without this line,
            # dropout stays on during scoring and the score changes on every run.
            # Trainer switches modes itself, so training is not affected.
            self.eval()

        self.to(self.device)

    @property
    def config(self) -> dict:
        return {key: getattr(self, key) for key in DEFAULT_CONFIG}

    def save(self, path: str):
        # CPU copies, so the file does not depend on the device used for training.
        torch.save({key: value.cpu() for key, value in self.state_dict().items()}, path)

    def init_model(self):
        self.embedding = nn.Embedding(self.input_dim, self.embedding_dim, padding_idx=PAD_ID)
        self.dropout_layer = nn.Dropout(self.dropout)

        if self.architecture == "bilstm":
            self.encoder = nn.LSTM(
                input_size=self.embedding_dim,
                hidden_size=self.hidden_dim,
                num_layers=self.num_layers,
                batch_first=True,
                bidirectional=True,
                # PyTorch applies this dropout only between stacked layers.
                dropout=self.dropout if self.num_layers > 1 else 0.0,
            )
            self.classifier = nn.Linear(2 * self.hidden_dim, self.output_dim)
        else:
            self.classifier = nn.Sequential(
                nn.Linear(self.embedding_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_dim, self.output_dim),
            )

    def forward(self, x):
        """x: (batch, seq_len) token ids, float because of Dataset. Returns logits (batch, output_dim)."""
        x = x.long()
        mask = x != PAD_ID                                   # (B, L), True on real tokens
        # A row of only [PAD] keeps its first position, so pooling has one value to use.
        mask[:, 0] |= ~mask.any(dim=1)
        embedded = self.dropout_layer(self.embedding(x))     # (B, L, E)

        if self.architecture == "bow":
            return self.classifier(self._masked_mean(embedded, mask))

        # Packing: the LSTM runs only over the real tokens of each sentence.
        # clamp(min=1): packing rejects length 0 (a row of only [PAD]).
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        outputs, _ = self.encoder(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True, total_length=x.size(1))  # (B, L, 2H)

        pooled = self._masked_max(outputs, mask)
        return self.classifier(self.dropout_layer(pooled))

    @staticmethod
    def _masked_mean(values, mask):
        mask = mask.unsqueeze(-1).to(values.dtype)
        return (values * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    @staticmethod
    def _masked_max(values, mask):
        # Padding gets the lowest possible value, so max never picks it.
        values = values.masked_fill(~mask.unsqueeze(-1), torch.finfo(values.dtype).min)
        return values.max(dim=1).values
