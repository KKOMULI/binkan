"""Independent, observed-input LSTM and train-only feature transformation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any, Iterable

import torch
from torch import Tensor, nn

from subway_crowding.models.baselines import Sample


@dataclass
class Features:
    stations: dict[str, int]
    mean: float
    scale: float

    @classmethod
    def fit(cls, samples: Iterable[Sample]) -> Features:
        """Fit vocabulary and a scalar crowding scale on train INPUTS only."""
        stations: set[str] = set()
        count, mean, m2 = 0, 0.0, 0.0
        for sample in samples:
            if sample["split"] != "train":
                raise ValueError("feature fitting requires train samples")
            for item in sample["inputs"]:
                stations.update((item["current_station"], item["next_station"]))
                for value in item["cars_percent"]:
                    count += 1
                    delta = value - mean
                    mean += delta / count
                    m2 += delta * (value - mean)
        if not count:
            raise ValueError("empty feature fitting dataset")
        return cls({station: i + 1 for i, station in enumerate(sorted(stations))},
                   mean, max(math.sqrt(m2 / count), 1e-6))

    def encode(self, sample: Sample) -> tuple[list[list[float]], list[list[int]]]:
        """Intentionally never reads targets, formation or future timestamps."""
        weekday = date.fromisoformat(sample["service_date"]).weekday()
        numeric, categorical = [], []
        inputs = sample["inputs"]
        if len(inputs) != 3:
            raise ValueError("expected three observed input stations")
        for index, item in enumerate(inputs):
            phase = 2 * math.pi * item["time_seconds"] / 86400
            gap = 0 if index == 0 else (item["time_seconds"] - inputs[index - 1]["time_seconds"]) / 1200
            numeric.append([(value - self.mean) / self.scale for value in item["cars_percent"]]
                           + [math.sin(phase), math.cos(phase)]
                           + [float(weekday == day) for day in range(7)] + [gap])
            categorical.append([self.stations.get(item["current_station"], 0),
                                self.stations.get(item["next_station"], 0)])
        return numeric, categorical

    def state(self) -> dict[str, Any]:
        return {"stations": self.stations, "mean": self.mean, "scale": self.scale}


class LSTMForecast(nn.Module):
    """3 observed station tokens -> 5 horizons x 10 cars, no teacher forcing."""

    def __init__(self, station_count: int, hidden_size: int = 64, embedding_size: int = 8) -> None:
        super().__init__()
        self.embedding = nn.Embedding(station_count + 1, embedding_size, padding_idx=0)
        self.lstm = nn.LSTM(20 + 2 * embedding_size, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.Linear(hidden_size, 50))
        # A residual forecast starts from current crowding, then learns its changes.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, numeric: Tensor, categorical: Tensor) -> Tensor:
        embeddings = self.embedding(categorical).flatten(start_dim=2)
        sequence, _ = self.lstm(torch.cat((numeric, embeddings), dim=-1))
        change = self.head(sequence[:, -1]).reshape(-1, 5, 10)
        return numeric[:, -1, :10].unsqueeze(1) + change


def predict_percent(model: LSTMForecast, features: Features, numeric: Tensor, categorical: Tensor) -> Tensor:
    """Fixed nonnegative output rule, also used during validation selection."""
    return (model(numeric, categorical) * features.scale + features.mean).clamp_min(0)
