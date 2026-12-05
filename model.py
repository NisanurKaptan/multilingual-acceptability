"""Sentence classifier for linguistic acceptability.

Every architecture embeds the tokens, encodes them, pools over the real
(non-padding) positions and classifies the pooled vector:

    "bilstm"       embedding -> BiLSTM              -> masked max-pooling -> linear   (main model)
    "bigru"        embedding -> BiGRU               -> masked max-pooling -> linear
    "cnn"          embedding -> 1D convolutions     -> masked max-pooling -> linear
    "transformer"  embedding + positions -> Transformer encoder -> masked max-pooling -> linear
    "bow"          embedding -> masked mean-pooling -> MLP                             (order-blind baseline)

With ensemble_size > 1 the model holds that many independent members of the
configured architecture and averages their class probabilities. Members are
trained one at a time (main.py uses ensemble_size 1) and joined afterwards by
experiments/build_ensemble.py.

The evaluation script builds the model with only input_dim, output_dim, device
and pretrained_path. So the hyperparameters of the submitted model must be the
defaults in DEFAULT_CONFIG, or the saved weights will not fit.
"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD_ID = 0  # Tokenizer puts [PAD] at id 0

ARCHITECTURES = ("bilstm", "bigru", "cnn", "transformer", "bow")

DEFAULT_CONFIG = {
    "architecture": "bilstm",
    "embedding_dim": 128,
    "hidden_dim": 128,   # RNN state per direction, CNN filters per kernel size, Transformer feed-forward width
    "num_layers": 1,     # RNN and Transformer layers (the CNN has one layer)
    "dropout": 0.3,
    "num_heads": 4,      # Transformer only; must divide embedding_dim
    "ensemble_size": 12, # members whose probabilities are averaged; 1 is a single model
}

CNN_KERNEL_SIZES = (2, 3, 4)  # filters look at word bigrams, trigrams and 4-grams
MAX_POSITIONS = 128           # Transformer position table; the tokenizer pads to 64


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

        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"architecture must be one of {ARCHITECTURES}, got {self.architecture!r}")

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
        if self.ensemble_size > 1:
            # Members are complete single models; the ensemble has no layers of its own.
            member_config = {**self.config, "ensemble_size": 1}
            self.members = nn.ModuleList(
                Model(self.input_dim, self.output_dim, device="cpu", **member_config)
                for _ in range(self.ensemble_size)
            )
            return

        self.embedding = nn.Embedding(self.input_dim, self.embedding_dim, padding_idx=PAD_ID)
        self.dropout_layer = nn.Dropout(self.dropout)

        if self.architecture in ("bilstm", "bigru"):
            rnn = nn.LSTM if self.architecture == "bilstm" else nn.GRU
            self.encoder = rnn(
                input_size=self.embedding_dim,
                hidden_size=self.hidden_dim,
                num_layers=self.num_layers,
                batch_first=True,
                bidirectional=True,
                # PyTorch applies this dropout only between stacked layers.
                dropout=self.dropout if self.num_layers > 1 else 0.0,
            )
            self.classifier = nn.Linear(2 * self.hidden_dim, self.output_dim)

        elif self.architecture == "cnn":
            # One convolution per n-gram size; _encode_cnn pads the input itself.
            self.encoder = nn.ModuleList(
                nn.Conv1d(self.embedding_dim, self.hidden_dim, kernel_size=k) for k in CNN_KERNEL_SIZES
            )
            self.classifier = nn.Linear(len(CNN_KERNEL_SIZES) * self.hidden_dim, self.output_dim)

        elif self.architecture == "transformer":
            if self.embedding_dim % self.num_heads != 0:
                raise ValueError(f"embedding_dim ({self.embedding_dim}) must be divisible by num_heads ({self.num_heads})")
            # Self-attention ignores order, so each position gets a learned vector.
            self.position_embedding = nn.Embedding(MAX_POSITIONS, self.embedding_dim)
            layer = nn.TransformerEncoderLayer(
                d_model=self.embedding_dim,
                nhead=self.num_heads,
                dim_feedforward=self.hidden_dim,
                dropout=self.dropout,
                batch_first=True,
                norm_first=True,  # LayerNorm before attention, as in the course's transformer block
            )
            # enable_nested_tensor=False: the fast path does not support norm_first and only warns.
            self.encoder = nn.TransformerEncoder(layer, num_layers=self.num_layers, enable_nested_tensor=False)
            self.final_norm = nn.LayerNorm(self.embedding_dim)  # pre-norm blocks leave the last output unnormalized
            self.classifier = nn.Linear(self.embedding_dim, self.output_dim)

        else:  # bow
            self.classifier = nn.Sequential(
                nn.Linear(self.embedding_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_dim, self.output_dim),
            )

    def forward(self, x):
        """x: (batch, seq_len) token ids, float because of Dataset. Returns logits (batch, output_dim)."""
        if self.ensemble_size > 1:
            # Mean of the members' probabilities, returned as log-probabilities:
            # argmax gives the same class, and cross-entropy accepts them as logits.
            probs = torch.stack([torch.softmax(member(x), dim=-1) for member in self.members]).mean(dim=0)
            return torch.log(probs.clamp_min(torch.finfo(probs.dtype).tiny))

        x = x.long()
        mask = x != PAD_ID                                   # (B, L), True on real tokens
        # A row of only [PAD] keeps its first position, so pooling has one value to use.
        mask[:, 0] |= ~mask.any(dim=1)
        embedded = self.embedding(x)                         # (B, L, E)

        if self.architecture == "bow":
            return self.classifier(self._masked_mean(self.dropout_layer(embedded), mask))

        if self.architecture in ("bilstm", "bigru"):
            outputs = self._encode_rnn(self.dropout_layer(embedded), mask)          # (B, L, 2H)
        elif self.architecture == "cnn":
            outputs = self._encode_cnn(self.dropout_layer(embedded), mask)          # (B, L, 3H)
        else:
            outputs = self._encode_transformer(embedded, mask)                      # (B, L, E)

        pooled = self._masked_max(outputs, mask)
        return self.classifier(self.dropout_layer(pooled))

    def _encode_rnn(self, embedded, mask):
        # Packing: the RNN runs only over the real tokens of each sentence.
        # clamp(min=1): packing rejects length 0 (a row of only [PAD]).
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        outputs, _ = self.encoder(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True, total_length=embedded.size(1))
        return outputs

    def _encode_cnn(self, embedded, mask):
        # [PAD] embeds to a zero vector (padding_idx), so a filter that reaches
        # past the end of a sentence sees zeros, as it does before the start.
        channels_first = embedded.transpose(1, 2)                                     # (B, E, L)
        features = []
        for conv in self.encoder:
            k = conv.kernel_size[0]
            # Pad so that output position i covers tokens i-(k-1)//2 .. i+k//2:
            # one output per token, also for even k, so the token mask still fits.
            padded = nn.functional.pad(channels_first, ((k - 1) // 2, k // 2))
            features.append(torch.relu(conv(padded)))                                # (B, H, L)
        return torch.cat(features, dim=1).transpose(1, 2)                             # (B, L, 3H)

    def _encode_transformer(self, embedded, mask):
        length = embedded.size(1)
        if length > MAX_POSITIONS:
            raise ValueError(f"sequence length {length} exceeds MAX_POSITIONS ({MAX_POSITIONS})")
        positions = torch.arange(length, device=embedded.device)
        hidden = self.dropout_layer(embedded + self.position_embedding(positions))
        # src_key_padding_mask is True where attention must not look: the padding.
        hidden = self.encoder(hidden, src_key_padding_mask=~mask)
        return self.final_norm(hidden)

    @staticmethod
    def _masked_mean(values, mask):
        mask = mask.unsqueeze(-1).to(values.dtype)
        return (values * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    @staticmethod
    def _masked_max(values, mask):
        # Padding gets the lowest possible value, so max never picks it.
        values = values.masked_fill(~mask.unsqueeze(-1), torch.finfo(values.dtype).min)
        return values.max(dim=1).values
