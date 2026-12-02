"""Diagnostic time/crowding stratification of fixed research-model predictions.

The five downtown corridors are the high-error northbound windows identified
in the earlier route report, not a pre-registered geographic treatment group.
Actual future crowding/change is used only to stratify evaluation outcomes.
"""

from __future__ import annotations

import json
import logging
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from subway_crowding.datasets.build import write_manifest
from subway_crowding.evaluation.baselines import fingerprint, read_samples
from subway_crowding.evaluation.segments import write_csv

LOGGER = logging.getLogger(__name__)
MODELS = ("lstm", "transformer")
NORTH_PAIRS = (("명동", "한성대입구"), ("숙대입구", "동대문역사문화공원"),
               ("회현", "혜화"), ("충무로", "성신여대입구"), ("서울역", "동대문"))
LEVELS = ("0", "(0,25)", "[25,50)", "[50,100)", "[100,inf)")
PERIODS = ("06시", "07~08시", "09~16시", "17~19시", "20시 이후")
COHORTS = ("downtown_north", "downtown_south", "other_north", "other_south")


def period(hour: int) -> str:
    if hour < 7:
        return PERIODS[0]
    if hour < 9:
        return PERIODS[1]
    if hour < 17:
        return PERIODS[2]
    if hour < 20:
        return PERIODS[3]
    return PERIODS[4]


def level_mask(values: np.ndarray, level: str) -> np.ndarray:
    if level == "0":
        return values == 0
    if level == "(0,25)":
        return (values > 0) & (values < 25)
    if level == "[25,50)":
        return (values >= 25) & (values < 50)
    if level == "[50,100)":
        return (values >= 50) & (values < 100)
    if level == "[100,inf)":
        return values >= 100
    raise ValueError(f"unknown crowding level: {level}")


def error_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    error = predicted - actual
    if not error.size or not np.isfinite(error).all():
        raise ValueError("metrics require nonempty finite cells")
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
            "bias": float(error.mean()), "predicted_mean": float(predicted.mean()),
            "under_by_10_fraction": float((error <= -10).mean()),
            "over_by_10_fraction": float((error >= 10).mean()),
            "absolute_error_ge_20_fraction": float((np.abs(error) >= 20).mean()),
            "sum_absolute_error": float(np.abs(error).sum()),
            "sum_squared_error": float(np.square(error).sum())}


def standardize(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare on shared period x actual-level x horizon support.

    Matched-support difference = composition + within-stratum difference,
    using right-hand stratum errors as the composition reference. Descriptive,
    not a causal decomposition (strata include realized future outcomes).
    """
    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        return row["period"], row["level"], row["horizon"]
    a, b = {key(row): row for row in left}, {key(row): row for row in right}
    common = sorted(k for k in a.keys() & b.keys()
                    if min(a[k]["cells"], b[k]["cells"]) >= 50
                    and min(a[k]["dates"], b[k]["dates"]) >= 3)
    if not common:
        raise ValueError("no shared standardization support")
    na = sum(a[k]["cells"] for k in common)
    nb = sum(b[k]["cells"] for k in common)
    results = {}
    for model in MODELS:
        raw_a = sum(a[k]["cells"] * a[k]["metrics"][model]["mae"] for k in common) / na
        raw_b = sum(b[k]["cells"] * b[k]["metrics"][model]["mae"] for k in common) / nb
        composition = sum((a[k]["cells"] / na - b[k]["cells"] / nb) * b[k]["metrics"][model]["mae"] for k in common)
        within = sum(a[k]["cells"] / na * (a[k]["metrics"][model]["mae"] - b[k]["metrics"][model]["mae"]) for k in common)
        pooled = {model_name: {} for model_name in ("left", "right")}
        for side, rows in (("left", a), ("right", b)):
            weights = {k: (a[k]["cells"] + b[k]["cells"]) / (na + nb) for k in common}
            pooled[side] = {"mae": sum(weights[k] * rows[k]["metrics"][model]["mae"] for k in common),
                            "rmse": math.sqrt(sum(weights[k] * rows[k]["metrics"][model]["rmse"] ** 2 for k in common))}
        assert abs(raw_a - raw_b - composition - within) < 1e-10
        results[model] = {"common_support_left_mae": raw_a, "common_support_right_mae": raw_b,
                          "common_support_raw_gap": raw_a - raw_b,
                          "composition_component": composition, "within_component": within,
                          "pooled_weights_left": pooled["left"], "pooled_weights_right": pooled["right"],
                          "pooled_weights_mae_gap": pooled["left"]["mae"] - pooled["right"]["mae"]}
    return {"strata": len(common), "left_cells": na, "right_cells": nb,
            "left_coverage": na / sum(row["cells"] for row in left),
            "right_coverage": nb / sum(row["cells"] for row in right), "models": results}


def analyze(data_dir: Path, output_dir: Path, reference_path: Path, route_path: Path,
            lstm_path: Path, transformer_path: Path) -> dict[str, Any]:
    import torch

    from subway_crowding.models.lstm import predict_percent as predict_lstm
    from subway_crowding.models.transformer import predict_percent as predict_transformer
    from subway_crowding.training.lstm import load_checkpoint as load_lstm, tensors
    from subway_crowding.training.transformer import load_checkpoint as load_transformer

    output_dir.mkdir(parents=True, exist_ok=True)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    route_reference = json.loads(route_path.read_text(encoding="utf-8"))
    hashes = {name: fingerprint(data_dir / name) for name in reference["input_sha256"]}
    if hashes != reference["input_sha256"] or hashes != route_reference["input_sha256"]:
        raise ValueError("dataset hashes differ from M5/route analysis")
    if fingerprint(lstm_path) != reference["reference_sha256"]["lstm_checkpoint"] or fingerprint(transformer_path) != reference["checkpoint_sha256"]:
        raise ValueError("fixed checkpoint hashes differ from M5")
    lstm, features, state = load_lstm(lstm_path)
    transformer, other_features, other_state = load_transformer(transformer_path)
    if features.state() != other_features.state() or state["config"]["batch_size"] != other_state["config"]["batch_size"]:
        raise ValueError("neural inference settings differ")
    order = route_reference["station_order_from_train"]
    rank = {station: index for index, station in enumerate(order)}
    north = set(NORTH_PAIRS)
    south = {(b, a) for a, b in north}

    def metadata(sample: dict[str, Any]) -> dict[str, Any]:
        pair = (sample["origin_station"], sample["targets"][-1]["current_station"])
        heading = "north" if rank[pair[1]] < rank[pair[0]] else "south"
        cohort = "downtown_north" if pair in north else "downtown_south" if pair in south else f"other_{heading}"
        hour = sample["prediction_time_seconds"] // 3600
        return {"cohort": cohort, "hour": hour, "period": period(hour), "route": "→".join(pair),
                "direction": heading, "date": sample["service_date"], "run": sample["run_id"]}

    # Training outcomes are counted only; models and their selection remain fixed.
    LOGGER.info("Counting train target distributions (no model fitting)")
    train_counts: dict[tuple[str, str, str], dict[str, int]] = defaultdict(lambda: {"samples": 0, "cells": 0})
    train_samples = defaultdict(int)
    for sample in read_samples(data_dir / "train.jsonl.gz", "train"):
        meta = metadata(sample)
        values = np.asarray([item["cars_percent"] for item in sample["targets"]])
        train_samples[meta["cohort"]] += 1
        for level in LEVELS:
            n = int(level_mask(values, level).sum())
            if n:
                row = train_counts[(meta["cohort"], meta["period"], level)]
                row["samples"] += 1
                row["cells"] += n

    samples = list(read_samples(data_dir / "test.jsonl.gz", "test"))
    if len(samples) != reference["splits"]["test"]["samples"]["all"]:
        raise ValueError("test sample count differs")
    metas = [metadata(sample) for sample in samples]
    actual = np.asarray([[item["cars_percent"] for item in sample["targets"]] for sample in samples], dtype=np.float64)
    current = np.asarray([sample["inputs"][-1]["cars_percent"] for sample in samples], dtype=np.float64)[:, None, :]
    numeric, categorical, _ = tensors(samples, features)
    predictions = {name: np.empty_like(actual) for name in MODELS}
    size = state["config"]["batch_size"]
    LOGGER.info("Inferring the fixed two models on all test windows")
    with torch.inference_mode():
        for start in range(0, len(samples), size):
            for name, model, predict in (("lstm", lstm, predict_lstm), ("transformer", transformer, predict_transformer)):
                predictions[name][start:start + size] = predict(model, features, numeric[start:start + size], categorical[start:start + size]).double().numpy()
    for name in MODELS:
        check = error_metrics(actual, predictions[name])
        for metric in ("mae", "rmse"):
            expected = reference["splits"]["test"]["metrics"]["all"][name]["overall"]["all"][metric]
            if abs(check[metric] - expected) > 1e-8:
                raise ValueError(f"global M5 {name}/{metric} mismatch")
    all_dates = np.asarray([meta["date"] for meta in metas])
    all_runs = np.asarray([meta["run"] for meta in metas])

    def summarize(indices: list[int], level: str | None = None, horizon: int | None = None,
                  jump: tuple[float, float] | None = None, daily: bool = False) -> dict[str, Any] | None:
        y = actual[indices]
        cur = np.broadcast_to(current[indices], y.shape)
        mask = np.ones(y.shape, dtype=bool)
        if level is not None:
            mask &= level_mask(y, level)
        if horizon is not None:
            mask[:, np.arange(5) != horizon - 1, :] = False
        if jump is not None:
            delta = np.abs(y - cur)
            mask &= (delta >= jump[0]) & (delta < jump[1])
        count = int(mask.sum())
        if not count:
            return None
        idx = np.asarray(indices)
        contributes = mask.any(axis=(1, 2))
        used = idx[contributes]
        out = {"samples": int(contributes.sum()), "cells": count,
               "dates": len(set(all_dates[used])), "runs": len(set(all_runs[used])),
               "actual_mean": float(y[mask].mean()), "actual_std": float(y[mask].std()),
               "mean_abs_change_from_current": float(np.abs(y - cur)[mask].mean()),
               "mean_change_from_current": float((y - cur)[mask].mean()),
               "actual_change_ge_15_fraction": float((np.abs(y - cur)[mask] >= 15).mean()),
               "metrics": {name: error_metrics(y[mask], predictions[name][indices][mask]) for name in MODELS}}
        out["transformer_minus_lstm_mae"] = out["metrics"]["transformer"]["mae"] - out["metrics"]["lstm"]["mae"]
        if daily:
            days = []
            for day in sorted(set(all_dates[used])):
                day_mask = mask & (all_dates[idx] == day)[:, None, None]
                days.append({"date": str(day), "cells": int(day_mask.sum()),
                             "metrics": {name: error_metrics(y[day_mask], predictions[name][indices][day_mask]) for name in MODELS}})
            out["daily"] = days
            out["transformer_daily_wins"] = sum(row["metrics"]["transformer"]["mae"] < row["metrics"]["lstm"]["mae"] for row in days)
            if len(days) >= 5:
                rng, estimates = random.Random(42), []
                for _ in range(2000):
                    chosen = rng.choices(days, k=len(days))
                    numerator = sum(row["metrics"]["transformer"]["sum_absolute_error"] - row["metrics"]["lstm"]["sum_absolute_error"] for row in chosen)
                    estimates.append(numerator / sum(row["cells"] for row in chosen))
                estimates.sort()
                out["paired_date_bootstrap_95ci"] = [estimates[49], estimates[1949]]
        return out

    def build(fields: tuple[str, ...], levels: bool = False, horizons: bool = False, daily: bool = False) -> list[dict[str, Any]]:
        groups: dict[tuple[Any, ...], list[int]] = defaultdict(list)
        for index, meta in enumerate(metas):
            groups[tuple(meta[field] for field in fields)].append(index)
        rows = []
        for key, indices in sorted(groups.items()):
            for level in LEVELS if levels else (None,):
                for horizon in range(1, 6) if horizons else (None,):
                    stats = summarize(indices, level, horizon, daily=daily)
                    if stats is not None:
                        row = {**dict(zip(fields, key)), **stats}
                        if level is not None:
                            row["level"] = level
                        if horizon is not None:
                            row["horizon"] = horizon
                        rows.append(row)
        return rows

    LOGGER.info("Aggregating time, actual crowding, route and horizon diagnostics")
    tables = {"cohort": build(("cohort",), daily=True),
              "cohort_hour": build(("cohort", "hour")),
              "cohort_period": build(("cohort", "period"), daily=True),
              "cohort_level": build(("cohort",), levels=True, daily=True),
              "cohort_hour_level": build(("cohort", "hour"), levels=True),
              "cohort_period_level_horizon": build(("cohort", "period"), levels=True, horizons=True),
              "cohort_horizon": build(("cohort",), horizons=True),
              "route_period": build(("cohort", "route", "period")),
              "route_level": build(("cohort", "route"), levels=True)}
    jumps = []
    for cohort in COHORTS:
        indices = [i for i, meta in enumerate(metas) if meta["cohort"] == cohort]
        for lower, upper in ((0, 5), (5, 15), (15, 30), (30, math.inf)):
            stats = summarize(indices, jump=(lower, upper))
            if stats:
                jumps.append({"cohort": cohort, "change_band": f"[{lower},{upper})", **stats})
    tables["cohort_actual_change"] = jumps
    comparisons = {}
    joint = tables["cohort_period_level_horizon"]
    for left, right in (("downtown_north", "other_north"), ("downtown_north", "downtown_south")):
        comparisons[f"{left}_vs_{right}"] = standardize([row for row in joint if row["cohort"] == left],
                                                       [row for row in joint if row["cohort"] == right])
    result = {"schema_version": 1, "task": "posthoc_downtown_error_diagnostics", "unit": "percentage_points",
              "downtown_north_pairs": [list(pair) for pair in NORTH_PAIRS],
              "definition": {"cohorts": "previous five high-error northbound corridors and exact reversed forecast paths; others by direction",
                             "time": "origin prediction hour, not future arrival time", "periods": list(PERIODS),
                             "levels": list(LEVELS), "level_unit": "each actual future station/car cell, not a whole-window mean",
                             "bias": "prediction minus actual; negative is underprediction",
                             "change": "each actual future cell minus same car at current origin",
                             "standardization": "shared period x actual crowding band x horizon cells; each side >=50 cells and >=3 dates; pooled-cell weights",
                             "inference": "post-hoc exploratory; no causal identification, multiplicity correction, or training-seed uncertainty"},
              "input_sha256": hashes, "reference_sha256": fingerprint(reference_path),
              "route_analysis_sha256": fingerprint(route_path), "checkpoint_sha256": {
                  "lstm": fingerprint(lstm_path), "transformer": fingerprint(transformer_path)},
              "source_sha256": fingerprint(Path(__file__)),
              "train_samples": dict(train_samples),
              "train_distribution": [{"cohort": key[0], "period": key[1], "level": key[2], **value}
                                     for key, value in sorted(train_counts.items())],
              "tables": tables, "standardized_comparisons": comparisons}
    write_manifest(result, output_dir / "analysis.json")
    for name, rows in tables.items():
        flat = []
        for row in rows:
            base = {key: value for key, value in row.items() if key not in ("metrics", "daily", "paired_date_bootstrap_95ci")}
            for model, metrics in row["metrics"].items():
                flat.append({**base, "model": model, **metrics})
        write_csv(flat, output_dir / f"{name}.csv")
    return result
