"""Independent Transformer over three observed station tokens, not car tokens."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from subway_crowding.models.lstm import Features


class TransformerForecast(nn.Module):
    """The same M4 features and residual output; full attention over known history."""

    def __init__(self, station_count: int, d_model: int = 48, nhead: int = 4,
                 feedforward_size: int = 192, readout_size: int = 64,
                 embedding_size: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model <= 0 or d_model % 2 or nhead <= 0 or d_model % nhead:
            raise ValueError("d_model must be positive, even and divisible by nhead")
        self.embedding = nn.Embedding(station_count + 1, embedding_size, padding_idx=0)
        self.projection = nn.Linear(20 + 2 * embedding_size, d_model)
        positions = torch.arange(3, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000) / d_model))
        encoding = torch.zeros(1, 3, d_model)
        encoding[0, :, 0::2] = torch.sin(positions * frequency)
        encoding[0, :, 1::2] = torch.cos(positions * frequency)
        self.register_buffer("position_encoding", encoding)
        layer = nn.TransformerEncoderLayer(d_model, nhead, feedforward_size, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d_model, readout_size), nn.GELU(), nn.Linear(readout_size, 50))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, numeric: Tensor, categorical: Tensor) -> Tensor:
        if numeric.ndim != 3 or numeric.shape[1:] != (3, 20):
            raise ValueError("expected numeric shape (batch, 3, 20)")
        if categorical.shape != (*numeric.shape[:2], 2):
            raise ValueError("expected categorical shape (batch, 3, 2)")
        embeddings = self.embedding(categorical).flatten(start_dim=2)
        tokens = self.projection(torch.cat((numeric, embeddings), dim=-1)) + self.position_encoding
        # Every token is an already observed station; a causal future mask is unnecessary.
        sequence = self.encoder(tokens)
        change = self.head(sequence[:, -1]).reshape(-1, 5, 10)
        return numeric[:, -1, :10].unsqueeze(1) + change


def predict_percent(model: TransformerForecast, features: Features, numeric: Tensor, categorical: Tensor) -> Tensor:
    return (model(numeric, categorical) * features.scale + features.mean).clamp_min(0)
