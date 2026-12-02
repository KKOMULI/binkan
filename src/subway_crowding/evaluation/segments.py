"""Post-hoc route/direction diagnostics for fixed M3-M5 models; no retraining."""

from __future__ import annotations

import csv
import json
import logging
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from subway_crowding.datasets.build import write_manifest
from subway_crowding.evaluation.baselines import fingerprint, read_samples
from subway_crowding.models.baselines import HistoricalAverage, Sample, persistence

LOGGER = logging.getLogger(__name__)
MODEL_NAMES = ("persistence", "historical_average", "lstm", "transformer")


def window_key(sample: Sample) -> tuple[str, ...]:
    return tuple(item["current_station"] for item in sample["inputs"] + sample["targets"])


def station_order(adjacency: dict[str, set[str]], start: str = "진접") -> list[str]:
    """Require a single unbranched chain observed in train, not a guessed topology."""
    ends = [station for station, neighbors in adjacency.items() if len(neighbors) == 1]
    if len(ends) != 2 or start not in ends or any(len(v) not in (1, 2) for v in adjacency.values()):
        raise ValueError("train station graph is not the expected single chain")
    order, previous, current = [], None, start
    while current is not None:
        if current in order:
            raise ValueError("station graph contains a cycle")
        order.append(current)
        following = adjacency[current] - {previous}
        if len(following) > 1:
            raise ValueError("ambiguous station order")
        previous, current = current, next(iter(following), None)
    if len(order) != len(adjacency):
        raise ValueError("station graph is disconnected")
    return order


def direction(key: tuple[str, ...], order: list[str]) -> str:
    rank = {station: index for index, station in enumerate(order)}
    steps = [rank[b] - rank[a] for a, b in zip(key, key[1:])]
    if all(step == 1 for step in steps):
        return f"{order[-1]} 쪽"
    if all(step == -1 for step in steps):
        return f"{order[0]} 쪽"
    raise ValueError(f"non-monotonic route: {key}")


@dataclass
class Bucket:
    samples: int = 0
    runs: set[str] = field(default_factory=set)
    days: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: dict[str, list[float]] = field(default_factory=lambda: {name: [0.0, 0.0] for name in MODEL_NAMES})

    def add(self, sample: Sample, totals: dict[str, tuple[float, float]]) -> None:
        self.samples += 1
        self.runs.add(sample["run_id"])
        day = self.days.setdefault(sample["service_date"],
                                   {"samples": 0, "errors": {name: [0.0, 0.0] for name in MODEL_NAMES}})
        day["samples"] += 1
        for name, (absolute, squared) in totals.items():
            self.errors[name][0] += absolute
            self.errors[name][1] += squared
            day["errors"][name][0] += absolute
            day["errors"][name][1] += squared

    def report(self, bootstrap_replicates: int = 2000) -> dict[str, Any]:
        cells = self.samples * 50
        metrics = {name: {"mae": value[0] / cells, "rmse": math.sqrt(value[1] / cells)}
                   for name, value in self.errors.items()}
        daily = {date: {"samples": day["samples"], "metrics": {
            name: {"mae": value[0] / (day["samples"] * 50),
                   "rmse": math.sqrt(value[1] / (day["samples"] * 50))}
            for name, value in day["errors"].items()}} for date, day in sorted(self.days.items())}
        mae_winner = min(metrics, key=lambda name: metrics[name]["mae"])
        rmse_winner = min(metrics, key=lambda name: metrics[name]["rmse"])
        delta = metrics["transformer"]["mae"] - metrics["lstm"]["mae"]
        interval = None
        # Paired resampling retains all windows/cars within each sampled date.
        if len(daily) >= 5 and bootstrap_replicates > 0:
            rng = random.Random(42)
            days = list(self.days.values())
            estimates = []
            for _ in range(bootstrap_replicates):
                chosen = rng.choices(days, k=len(days))
                difference = sum(day["errors"]["transformer"][0] - day["errors"]["lstm"][0] for day in chosen)
                estimates.append(difference / (50 * sum(day["samples"] for day in chosen)))
            estimates.sort()
            interval = [estimates[int(0.025 * (len(estimates) - 1))],
                        estimates[int(0.975 * (len(estimates) - 1))]]
        return {"samples": self.samples, "cells": cells, "runs": len(self.runs), "dates": len(daily),
                "low_support": self.samples < 100 or len(daily) < 5,
                "metrics": metrics, "best_mae_model": mae_winner, "best_rmse_model": rmse_winner,
                "transformer_minus_lstm_mae": delta, "paired_date_bootstrap_95ci": interval,
                "transformer_daily_mae_wins": sum(day["metrics"]["transformer"]["mae"] < day["metrics"]["lstm"]["mae"] for day in daily.values()),
                "daily": daily}


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(data_dir: Path, output_dir: Path, reference_path: Path,
            lstm_checkpoint: Path, transformer_checkpoint: Path) -> dict[str, Any]:
    import torch

    from subway_crowding.models.lstm import predict_percent as predict_lstm
    from subway_crowding.models.transformer import predict_percent as predict_transformer
    from subway_crowding.training.lstm import load_checkpoint as load_lstm, tensors
    from subway_crowding.training.transformer import load_checkpoint as load_transformer

    output_dir.mkdir(parents=True, exist_ok=True)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if reference["task"] != "research_observed_3_to_5" or reference["unit"] != "percentage_points":
        raise ValueError("incompatible M5 reference")
    hashes = {name: fingerprint(data_dir / name) for name in reference["input_sha256"]}
    if hashes != reference["input_sha256"]:
        raise ValueError("M2 data changed since M5")
    if fingerprint(lstm_checkpoint) != reference["reference_sha256"]["lstm_checkpoint"] or fingerprint(transformer_checkpoint) != reference["checkpoint_sha256"]:
        raise ValueError("selected model checkpoint changed since M5")
    lstm, features, lstm_state = load_lstm(lstm_checkpoint)
    transformer, other_features, transformer_state = load_transformer(transformer_checkpoint)
    if features.state() != other_features.state():
        raise ValueError("feature transformations differ")
    size = lstm_state["config"]["batch_size"]
    if size != transformer_state["config"]["batch_size"]:
        raise ValueError("batch sizes differ")
    manifest = reference["training"]["m2_manifest"]
    counts: dict[str, Counter] = {split: Counter() for split in ("train", "val", "test")}
    adjacency: dict[str, set[str]] = defaultdict(set)

    def train_stream() -> Iterable[Sample]:
        for sample in read_samples(data_dir / "train.jsonl.gz", "train"):
            counts["train"][window_key(sample)] += 1
            for item in sample["inputs"] + sample["targets"]:
                a, b = item["current_station"], item["next_station"]
                adjacency[a].add(b)
                adjacency[b].add(a)
            yield sample

    LOGGER.info("Fitting the unchanged train-only Historical Average and counting routes")
    ha = HistoricalAverage().fit(train_stream())
    if sum(counts["train"].values()) != manifest["sample_counts"]["train"]:
        raise ValueError("train count differs from manifest")
    order = station_order(adjacency)
    buckets: dict[str, dict[tuple[str, ...], Bucket]] = {}
    direction_buckets: dict[str, dict[str, Bucket]] = {}
    global_buckets = {}
    with torch.inference_mode():
        for split in ("val", "test"):
            LOGGER.info("Evaluating all four fixed models by route on %s", split)
            routes: dict[tuple[str, ...], Bucket] = defaultdict(Bucket)
            directions: dict[str, Bucket] = defaultdict(Bucket)
            overall = Bucket()
            samples = list(read_samples(data_dir / f"{split}.jsonl.gz", split))
            if len(samples) != manifest["sample_counts"][split]:
                raise ValueError("evaluation count differs from manifest")
            numeric, categorical, _ = tensors(samples, features)
            for start in range(0, len(samples), size):
                batch = samples[start:start + size]
                actual = torch.tensor([[item["cars_percent"] for item in sample["targets"]] for sample in batch], dtype=torch.float64)
                predictions = {
                    "persistence": torch.tensor([persistence(sample) for sample in batch], dtype=torch.float64),
                    "historical_average": torch.tensor([ha.predict(sample)[0] for sample in batch], dtype=torch.float64),
                    "lstm": predict_lstm(lstm, features, numeric[start:start + size], categorical[start:start + size]).double(),
                    "transformer": predict_transformer(transformer, features, numeric[start:start + size], categorical[start:start + size]).double()}
                totals = {}
                for name, prediction in predictions.items():
                    error = prediction - actual
                    if not torch.isfinite(error).all():
                        raise ValueError("non-finite error")
                    totals[name] = (error.abs().sum(dim=(1, 2)).tolist(), error.square().sum(dim=(1, 2)).tolist())
                for index, sample in enumerate(batch):
                    key = window_key(sample)
                    counts[split][key] += 1
                    heading = direction(key, order)
                    cell_totals = {name: (value[0][index], value[1][index]) for name, value in totals.items()}
                    routes[key].add(sample, cell_totals)
                    directions[heading].add(sample, cell_totals)
                    overall.add(sample, cell_totals)
            # Match the already published global results before interpreting subgroups.
            overall_report = overall.report(0)
            for name in MODEL_NAMES:
                expected = reference["splits"][split]["metrics"]["all"][name]["overall"]["all"]
                for metric in ("mae", "rmse"):
                    if abs(overall_report["metrics"][name][metric] - expected[metric]) > 1e-8:
                        raise ValueError(f"{split}/{name}/{metric} differs from published M5")
            buckets[split], direction_buckets[split], global_buckets[split] = routes, directions, overall_report
    all_keys = set().union(*(set(counter) for counter in counts.values()))
    route_reports = []
    rank = {station: index for index, station in enumerate(order)}
    for key in sorted(all_keys, key=lambda key: (direction(key, order), rank[key[2]])):
        reports = {split: buckets[split][key].report() for split in ("val", "test") if key in buckets[split]}
        val_best = reports.get("val", {}).get("best_mae_model")
        test_best = reports.get("test", {}).get("best_mae_model")
        route_reports.append({"window_stations": list(key), "input_stations": list(key[:3]),
                              "forecast_stations": list(key[2:]), "origin": key[2], "last_target": key[-1],
                              "direction": direction(key, order), "sample_counts": {split: counts[split][key] for split in counts},
                              "validation_best_mae_model": val_best,
                              "validation_and_test_mae_winner_agree": val_best == test_best if val_best and test_best else None,
                              "splits": reports})
    result = {"schema_version": 1, "task": "posthoc_route_direction_diagnostics", "unit": "percentage_points",
              "group_definition": "exact 8 station window; display current origin through fifth future station",
              "direction_definition": "toward endpoint of train-observed station chain, not an actual destination headsign",
              "station_order_from_train": order, "input_sha256": hashes,
              "reference_sha256": fingerprint(reference_path), "checkpoint_sha256": {
                  "lstm": fingerprint(lstm_checkpoint), "transformer": fingerprint(transformer_checkpoint)},
              "uncertainty": {"method": "paired date cluster percentile bootstrap of Transformer minus LSTM MAE",
                              "replicates": 2000, "seed": 42, "minimum_dates": 5,
                              "limitations": "exploratory; no multiplicity correction or training-seed uncertainty",
                              "low_support_flag": "samples < 100 or dates < 5; flag only, no rows excluded"},
              "overall": global_buckets,
              "directions": {split: {key: value.report() for key, value in groups.items()}
                             for split, groups in direction_buckets.items()}, "routes": route_reports}
    write_manifest(result, output_dir / "analysis.json")
    rows = []
    for route in route_reports:
        for split, report in route["splits"].items():
            for name, metrics in report["metrics"].items():
                rows.append({"direction": route["direction"], "origin": route["origin"], "last_target": route["last_target"],
                             "full_window": "→".join(route["window_stations"]), "split": split,
                             **{f"{key}_samples": value for key, value in route["sample_counts"].items()},
                             "runs": report["runs"], "dates": report["dates"], "low_support": report["low_support"],
                             "model": name, **metrics})
    write_csv(rows, output_dir / "route_metrics.csv")
    rows = [{"direction": heading, "split": split, "samples": report["samples"], "runs": report["runs"],
             "dates": report["dates"], "model": name, **metrics}
            for split, groups in result["directions"].items() for heading, report in groups.items()
            for name, metrics in report["metrics"].items()]
    write_csv(rows, output_dir / "direction_metrics.csv")
    return result
