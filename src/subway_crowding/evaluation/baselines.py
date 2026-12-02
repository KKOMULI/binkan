"""Reproducible M3 evaluation of the unchanged M2 splits."""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import math
import platform
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterator

from subway_crowding.ingestion.audit import PILOT_STATIONS
from subway_crowding.models.baselines import HistoricalAverage, Sample, persistence

LOGGER = logging.getLogger(__name__)
RANGES = {"train": ("2026-06-01", "2026-07-12"),
          "val": ("2026-07-13", "2026-07-21"),
          "test": ("2026-07-22", "2026-07-31")}


def read_samples(path: Path, split: str) -> Iterator[Sample]:
    """Fail closed on a wrong split, non-finite values or malformed windows."""
    seen: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                sample = json.loads(line)
                if sample["split"] != split or not RANGES[split][0] <= sample["service_date"] <= RANGES[split][1]:
                    raise ValueError("split/date mismatch")
                date.fromisoformat(sample["service_date"])
                if not sample["run_id"].startswith(sample["service_date"] + ":"):
                    raise ValueError("run/date mismatch")
                if sample["sample_id"] in seen:
                    raise ValueError("duplicate sample ID")
                seen.add(sample["sample_id"])
                if len(sample["inputs"]) != 3 or len(sample["targets"]) != 5:
                    raise ValueError("expected 3 input / 5 future stations")
                window = sample["inputs"] + sample["targets"]
                for item in window:
                    values = item["cars_percent"]
                    if len(values) != 10 or any(not math.isfinite(v) or v < 0 for v in values):
                        raise ValueError("invalid car values")
                for left, right in zip(window, window[1:]):
                    if left["next_station"] != right["current_station"] or not 0 < right["time_seconds"] - left["time_seconds"] <= 1200:
                        raise ValueError("broken station/time continuity")
                if sample["prediction_time_seconds"] != sample["inputs"][-1]["time_seconds"] or sample["origin_station"] != sample["inputs"][-1]["current_station"]:
                    raise ValueError("origin mismatch")
                yield sample
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error


@dataclass
class ErrorTotals:
    count: int = 0
    absolute: float = 0.0
    squared: float = 0.0

    def add(self, actual: float, predicted: float) -> None:
        error = predicted - actual
        self.count += 1
        self.absolute += abs(error)
        self.squared += error * error

    def report(self) -> dict[str, Any]:
        return {"cells": self.count,
                "mae": self.absolute / self.count if self.count else None,
                "rmse": math.sqrt(self.squared / self.count) if self.count else None}


class Metrics:
    def __init__(self) -> None:
        self.groups: dict[str, dict[str, ErrorTotals]] = {
            name: defaultdict(ErrorTotals) for name in
            ("overall", "horizon", "origin_hour", "target_station", "actual_crowding", "date", "nonzero_targets")}

    def add(self, sample: Sample, predicted: list[list[float]]) -> None:
        for horizon, target in enumerate(sample["targets"]):
            for actual, estimate in zip(target["cars_percent"], predicted[horizon], strict=True):
                band = "0" if actual == 0 else "(0,25)" if actual < 25 else "[25,50)" if actual < 50 else "[50,100)" if actual < 100 else "[100,inf)"
                keys = [("overall", "all"), ("horizon", str(horizon + 1)),
                        ("origin_hour", str(sample["prediction_time_seconds"] // 3600)),
                        ("target_station", target["current_station"]),
                        ("actual_crowding", band), ("date", sample["service_date"])]
                if actual != 0:
                    keys.append(("nonzero_targets", "all"))
                for group, key in keys:
                    self.groups[group][key].add(actual, estimate)

    def report(self) -> dict[str, Any]:
        return {name: {key: value.report() for key, value in sorted(groups.items())}
                for name, groups in self.groups.items()}


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate(data_dir: Path) -> dict[str, Any]:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["input_stations"] != 3 or manifest["future_stations"] != 5:
        raise ValueError("incompatible M2 manifest")
    models = {"historical_average": HistoricalAverage(),
              "historical_average_nozero_fit": HistoricalAverage(exclude_zero=True)}
    for name, model in models.items():
        LOGGER.info("Fitting %s on train only", name)
        model.fit(read_samples(data_dir / "train.jsonl.gz", "train"))
        if model.fit_samples != manifest["sample_counts"]["train"]:
            raise ValueError("train count differs from manifest")
    reports = {}
    for split in ("val", "test"):
        LOGGER.info("Evaluating %s", split)
        metrics = {scope: {name: Metrics() for name in ["persistence", *models]}
                   for scope in ("all", "pilot")}
        fallback = {name: Counter() for name in models}
        samples = Counter()
        runs: set[str] = set()
        for sample in read_samples(data_dir / f"{split}.jsonl.gz", split):
            predictions = {"persistence": persistence(sample)}
            for name, model in models.items():
                predictions[name], levels = model.predict(sample)
                fallback[name].update(levels)
            scopes = ["all"]
            if [sample["origin_station"], *[item["current_station"] for item in sample["targets"]]] == list(PILOT_STATIONS):
                scopes.append("pilot")
            runs.add(sample["run_id"])
            for scope in scopes:
                samples[scope] += 1
                for name, prediction in predictions.items():
                    metrics[scope][name].add(sample, prediction)
        if samples["all"] != manifest["sample_counts"][split] or samples["pilot"] != manifest["pilot_sample_counts"][split]:
            raise ValueError(f"{split} count differs from manifest")
        reports[split] = {"samples": dict(samples), "runs": len(runs),
                          "ha_lookup_cells_by_level": fallback,
                          "metrics": {scope: {name: value.report() for name, value in models_metrics.items()}
                                      for scope, models_metrics in metrics.items()}}
    return {"schema_version": 1, "task": "research_observed_3_to_5", "unit": "percentage_points",
            "python": platform.python_version(), "randomness": "none",
            "config": {"hour_bin_seconds": 3600, "weekday": "Monday=0 through Sunday=6",
                       "ha_levels": ["origin+next+weekday+origin_hour+horizon+car",
                                     "origin+next+weekday+horizon+car", "origin+next+horizon+car",
                                     "horizon+car", "car"],
                       "minimum_cell_count": 1, "model_selection": "none; fixed before evaluation",
                       "training_weight": "one target cell per M2 window/horizon; overlapping windows retained",
                       "zero_policy": "primary retains zeros; sensitivity refits HA excluding zero labels and scores nonzero targets; persistence inputs unchanged"},
            "m2_manifest": manifest,
            "input_sha256": {name: fingerprint(data_dir / name) for name in
                             ("manifest.json", "train.jsonl.gz", "val.jsonl.gz", "test.jsonl.gz")},
            "fit_samples": {name: model.fit_samples for name, model in models.items()},
            "splits": reports}
