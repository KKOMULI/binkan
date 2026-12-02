"""Standard-library baselines; predictions consume observed inputs only."""

from __future__ import annotations

from collections import Counter
from datetime import date
from typing import Any, Iterable

Sample = dict[str, Any]


def context(sample: Sample) -> tuple[str, str, int, int]:
    """Use origin clock time, never the future observations' timestamps."""
    current = sample["inputs"][-1]
    return (current["current_station"], current["next_station"],
            date.fromisoformat(sample["service_date"]).weekday(),
            sample["prediction_time_seconds"] // 3600)


def persistence(sample: Sample) -> list[list[float]]:
    return [list(sample["inputs"][-1]["cars_percent"]) for _ in range(5)]


class HistoricalAverage:
    """Direct seasonal mean for each origin/direction and future horizon.

    Conditioning on the origin's clock avoids using future arrival times.
    Sparse cells back off through fixed levels, without validation tuning.
    """

    def __init__(self, *, exclude_zero: bool = False) -> None:
        self.exclude_zero = exclude_zero
        self.totals: dict[tuple[Any, ...], list[float]] = {}
        self.fit_samples = 0

    @staticmethod
    def keys(ctx: tuple[str, str, int, int], horizon: int, car: int) -> list[tuple[Any, ...]]:
        station, following, weekday, hour = ctx
        return [(0, station, following, weekday, hour, horizon, car),
                (1, station, following, weekday, horizon, car),
                (2, station, following, horizon, car),
                (3, horizon, car), (4, car)]

    def fit(self, samples: Iterable[Sample]) -> HistoricalAverage:
        if self.fit_samples:
            raise ValueError("fit requires a fresh model")
        for sample in samples:
            if sample["split"] != "train":
                raise ValueError("Historical Average may fit train samples only")
            ctx = context(sample)
            for horizon, target in enumerate(sample["targets"]):
                for car, value in enumerate(target["cars_percent"]):
                    if self.exclude_zero and value == 0:
                        continue
                    for key in self.keys(ctx, horizon, car):
                        accumulator = self.totals.setdefault(key, [0.0, 0])
                        accumulator[0] += value
                        accumulator[1] += 1
            self.fit_samples += 1
        if not self.fit_samples:
            raise ValueError("empty train dataset")
        if any((4, car) not in self.totals for car in range(10)):
            raise ValueError("no usable train observations for at least one car")
        return self

    def predict(self, sample: Sample) -> tuple[list[list[float]], Counter[str]]:
        if not self.fit_samples:
            raise ValueError("model is not fitted")
        ctx = context(sample)
        result: list[list[float]] = []
        levels: Counter[str] = Counter()
        for horizon in range(5):
            row = []
            for car in range(10):
                for key in self.keys(ctx, horizon, car):
                    if key in self.totals:
                        total, count = self.totals[key]
                        row.append(total / count)
                        levels[str(key[0])] += 1
                        break
            result.append(row)
        return result, levels
