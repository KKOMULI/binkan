"""Train-only travel times and deterministic journey car selection."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from subway_crowding.evaluation.segments import station_order
from subway_crowding.models.baselines import Sample


class TravelTimes:
    """Mean directed-edge elapsed seconds from unique TRAIN transitions.

    Repeated occurrences of the same transition in overlapping M2 windows
    contribute once. Missing edges are unsupported rather than interpolated.
    """

    def __init__(self) -> None:
        self._seen: set[tuple[Any, ...]] = set()
        self.edges: dict[tuple[str, str], list[float]] = {}
        self.adjacency: dict[str, set[str]] = defaultdict(set)
        self.order: list[str] = []
        self.samples = 0

    def observe_train(self, sample: Sample) -> None:
        if self.order:
            raise ValueError("travel time statistics already finalized")
        if sample["split"] != "train":
            raise ValueError("travel times require train samples only")
        observations = sample["inputs"] + sample["targets"]
        for item in observations:
            a, b = item["current_station"], item["next_station"]
            self.adjacency[a].add(b)
            self.adjacency[b].add(a)
        for left, right in zip(observations, observations[1:]):
            seconds = right["time_seconds"] - left["time_seconds"]
            if left["next_station"] != right["current_station"] or not 0 < seconds <= 1200:
                raise ValueError("invalid training transition")
            key = (sample["run_id"], left["time_seconds"], right["time_seconds"],
                   left["current_station"], right["current_station"])
            if key in self._seen:
                continue
            self._seen.add(key)
            edge = (left["current_station"], right["current_station"])
            totals = self.edges.setdefault(edge, [0.0, 0, float(seconds), float(seconds)])
            totals[0] += seconds
            totals[1] += 1
            totals[2] = min(totals[2], seconds)
            totals[3] = max(totals[3], seconds)
        self.samples += 1

    def finalize(self, start_station: str = "진접") -> None:
        self.order = station_order(self.adjacency, start_station)

    def path_and_seconds(self, observed_sample: Sample, length: int = 5) -> tuple[list[str], list[float]]:
        """Only reads the observed current/next station, never target timestamps."""
        if not self.order or not 1 <= length <= 5:
            raise ValueError("unfitted times or unsupported journey length")
        current = observed_sample["inputs"][-1]
        origin = self.order.index(current["current_station"])
        next_index = self.order.index(current["next_station"])
        step = next_index - origin
        if abs(step) != 1 or not 0 <= origin + length * step < len(self.order):
            raise ValueError("unsupported station direction or journey")
        path = [self.order[origin + offset * step] for offset in range(length + 1)]
        seconds = []
        for a, b in zip(path, path[1:]):
            if (a, b) not in self.edges:
                raise ValueError(f"no train travel-time support: {a}->{b}")
            total, count, _, _ = self.edges[(a, b)]
            seconds.append(total / count)
        return path, seconds

    def report(self) -> dict[str, Any]:
        return {"fit_split": "train", "fit_samples": self.samples, "unique_transitions": len(self._seen),
                "station_order": self.order, "estimator": "arithmetic mean of unique directed train transitions",
                "edges": [{"origin": a, "destination": b, "observations": int(values[1]),
                           "mean_seconds": values[0] / values[1], "min_seconds": values[2], "max_seconds": values[3]}
                          for (a, b), values in sorted(self.edges.items())]}


def car_scores(trajectory: np.ndarray, seconds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Accept (H,10) or (N,H,10); return time-weighted mean and unweighted peak."""
    values, weights = np.asarray(trajectory, dtype=np.float64), np.asarray(seconds, dtype=np.float64)
    single = values.ndim == 2
    if single:
        values = values[None]
        if weights.ndim == 1:
            weights = weights[None]
    if values.ndim != 3 or values.shape[-1] != 10 or not 1 <= values.shape[1] <= 5:
        raise ValueError("trajectory must contain 1..5 stations and all 10 cars")
    if weights.shape != values.shape[:2] or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("positive finite weights required for every segment")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("complete finite nonnegative crowding required")
    means = (values * weights[:, :, None]).sum(axis=1) / weights.sum(axis=1)[:, None]
    peaks = values.max(axis=1)
    return (means[0], peaks[0]) if single else (means, peaks)


def choose_cars(means: np.ndarray, peaks: np.ndarray, tolerance: float = 1e-9) -> np.ndarray:
    """Smallest mean, then smallest peak, then lowest 1-based car number."""
    means, peaks = np.asarray(means), np.asarray(peaks)
    if means.ndim != 2 or means.shape[1] != 10 or peaks.shape != means.shape:
        raise ValueError("mean/peak arrays must have shape (samples,10)")
    if tolerance < 0 or not np.isfinite(means).all() or not np.isfinite(peaks).all():
        raise ValueError("invalid car scores or tolerance")
    best_mean = np.abs(means - means.min(axis=1)[:, None]) <= tolerance
    smallest_peak = np.where(best_mean, peaks, np.inf).min(axis=1)
    finalists = best_mean & (np.abs(peaks - smallest_peak[:, None]) <= tolerance)
    return finalists.argmax(axis=1) + 1


def recommend_car(trajectory: np.ndarray, seconds: np.ndarray) -> int:
    means, peaks = car_scores(trajectory, seconds)
    if means.ndim != 1:
        raise ValueError("recommend_car accepts one journey")
    return int(choose_cars(means[None], peaks[None])[0])
