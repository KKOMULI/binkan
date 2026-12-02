"""M6 historical journey recommendation evaluation with fixed M3-M5 models."""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from subway_crowding.datasets.build import write_manifest
from subway_crowding.evaluation.baselines import fingerprint, read_samples
from subway_crowding.evaluation.segments import direction, write_csv
from subway_crowding.ingestion.audit import PILOT_STATIONS
from subway_crowding.models.baselines import HistoricalAverage, persistence
from subway_crowding.recommendation.journey import TravelTimes, car_scores, choose_cars

LOGGER = logging.getLogger(__name__)
MODELS = ("current_min", "historical_average", "lstm", "transformer")


def comparison(forecast_mae: dict[str, np.ndarray], regrets: dict[str, np.ndarray],
               choices: dict[str, np.ndarray], mask: np.ndarray, eps: float) -> dict[str, Any]:
    a = forecast_mae["transformer"][mask] - forecast_mae["lstm"][mask]
    b = regrets["transformer"][mask] - regrets["lstm"][mask]
    comparable = (np.abs(a) > eps) & (np.abs(b) > eps)
    return {"samples": int(mask.sum()), "different_recommended_car": int((choices["lstm"][mask] != choices["transformer"][mask]).sum()),
            "lstm_lower_mae_but_higher_regret": int(((a > eps) & (b < -eps)).sum()),
            "transformer_lower_mae_but_higher_regret": int(((a < -eps) & (b > eps)).sum()),
            "both_mae_and_regret_differ": int(comparable.sum()),
            "opposite_order_fraction_among_comparable": float(((a * b < 0) & comparable).sum() / comparable.sum()) if comparable.any() else None}


def summarize(mask: np.ndarray, days: np.ndarray, runs: np.ndarray, actual_scores: np.ndarray,
              predicted_scores: dict[str, np.ndarray], choices: dict[str, np.ndarray],
              forecast_mae: dict[str, np.ndarray], forecast_mse: dict[str, np.ndarray],
              config: dict[str, Any], confidence: bool = False) -> dict[str, Any]:
    ids = np.flatnonzero(mask)
    if not len(ids):
        return {"samples": 0, "models": {}}
    eps = config["tie_tolerance"]
    actual = actual_scores[ids]
    oracle = actual.min(axis=1)
    model_stats, costs, regrets, hits = {}, {}, {}, {}
    baseline_cost = actual[np.arange(len(ids)), choices["current_min"][ids] - 1]
    baseline_mean = baseline_cost.mean()
    unique_days = np.unique(days[ids])
    daily = {}
    for name in MODELS:
        selected = choices[name][ids] - 1
        exposure = actual[np.arange(len(ids)), selected]
        regret = exposure - oracle
        if (regret < -eps).any():
            raise ValueError("negative actual regret")
        regret = np.maximum(regret, 0)
        top1 = regret <= eps
        costs[name], regrets[name], hits[name] = exposure, regret, top1
        prediction = predicted_scores[name][ids]
        centered_error = ((prediction - prediction.mean(axis=1)[:, None])
                          - (actual - actual.mean(axis=1)[:, None]))
        model_stats[name] = {
            "forecast_mae": float(forecast_mae[name][ids].mean()),
            "forecast_rmse": float(np.sqrt(forecast_mse[name][ids].mean())),
            "journey_score_mae": float(np.abs(prediction - actual).mean()),
            "centered_journey_score_mae": float(np.abs(centered_error).mean()),
            "mean_regret": float(regret.mean()), "top1": float(top1.mean()),
            "mean_actual_exposure": float(exposure.mean()),
            "exposure_reduction_vs_current_pp": float((baseline_cost - exposure).mean()),
            "exposure_reduction_vs_current_pct": float(100 * (baseline_mean - exposure.mean()) / baseline_mean) if baseline_mean > eps else None,
            "near_optimal_1pp": float((regret <= config["near_optimal_tolerance_pp"]).mean()),
            "regret_p50": float(np.quantile(regret, .5)), "regret_p90": float(np.quantile(regret, .9)),
            "regret_p95": float(np.quantile(regret, .95)),
            "recommended_car_counts": np.bincount(selected, minlength=10).tolist()}
    for day in unique_days:
        selection = days[ids] == day
        daily[str(day)] = {"samples": int(selection.sum()), "models": {
            name: {"mean_regret": float(regrets[name][selection].mean()), "top1": float(hits[name][selection].mean()),
                   "mean_actual_exposure": float(costs[name][selection].mean())} for name in MODELS}}
    paired_intervals = {}
    if confidence and len(unique_days) >= 5:
        rng = np.random.default_rng(config["bootstrap_seed"])
        draw = rng.integers(0, len(unique_days), size=(config["bootstrap_replicates"], len(unique_days)))
        n = np.asarray([daily[str(day)]["samples"] for day in unique_days])
        denominator = n[draw].sum(axis=1)
        bootstrap = {}
        for name in MODELS:
            bootstrap[name] = {}
            for metric in ("mean_regret", "top1", "mean_actual_exposure"):
                totals = np.asarray([daily[str(day)]["models"][name][metric] * n[index] for index, day in enumerate(unique_days)])
                bootstrap[name][metric] = totals[draw].sum(axis=1) / denominator
                model_stats[name][metric + "_95ci"] = np.quantile(bootstrap[name][metric], [.025, .975]).tolist()
        for left, right in (("lstm", "current_min"), ("transformer", "current_min"), ("transformer", "lstm")):
            paired_intervals[f"{left}_minus_{right}"] = {
                metric: np.quantile(bootstrap[left][metric] - bootstrap[right][metric], [.025, .975]).tolist()
                for metric in ("mean_regret", "top1", "mean_actual_exposure")}
    sorted_actual = np.sort(actual, axis=1)
    best_forecast = min(model_stats, key=lambda name: model_stats[name]["forecast_mae"])
    best_regret = min(model_stats, key=lambda name: model_stats[name]["mean_regret"])
    best_forecast_models = [name for name in MODELS if abs(model_stats[name]["forecast_mae"] - model_stats[best_forecast]["forecast_mae"]) <= eps]
    best_regret_models = [name for name in MODELS if abs(model_stats[name]["mean_regret"] - model_stats[best_regret]["mean_regret"]) <= eps]
    full_regrets = {name: np.zeros(len(mask)) for name in MODELS}
    for name in MODELS:
        full_regrets[name][ids] = regrets[name]
    return {"samples": len(ids), "runs": len(set(runs[ids])), "dates": len(unique_days),
            "mean_oracle_exposure": float(oracle.mean()),
            "actual_unique_optimal_fraction": float((sorted_actual[:, 1] - sorted_actual[:, 0] > eps).mean()),
            "mean_best_second_car_gap": float((sorted_actual[:, 1] - sorted_actual[:, 0]).mean()),
            "models": model_stats, "best_forecast_mae_model": best_forecast,
            "best_regret_model": best_regret, "best_forecast_mae_models": best_forecast_models,
            "best_regret_models": best_regret_models,
            "mae_and_regret_winner_agree": bool(set(best_forecast_models) & set(best_regret_models)),
            "lstm_transformer_sample_comparison": comparison(forecast_mae, full_regrets, choices, mask, eps),
            "paired_date_bootstrap_95ci": paired_intervals, "daily": daily}


def evaluate(data_dir: Path, output_dir: Path, reference_path: Path, lstm_path: Path,
             transformer_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    import torch

    from subway_crowding.models.lstm import predict_percent as predict_lstm
    from subway_crowding.models.transformer import predict_percent as predict_transformer
    from subway_crowding.training.lstm import load_checkpoint as load_lstm, tensors
    from subway_crowding.training.transformer import load_checkpoint as load_transformer

    output_dir.mkdir(parents=True, exist_ok=True)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if reference["task"] != "research_observed_3_to_5" or reference["unit"] != "percentage_points":
        raise ValueError("incompatible fixed M5 reference")
    hashes = {name: fingerprint(data_dir / name) for name in reference["input_sha256"]}
    if hashes != reference["input_sha256"]:
        raise ValueError("dataset changed since M5")
    if fingerprint(lstm_path) != reference["reference_sha256"]["lstm_checkpoint"] or fingerprint(transformer_path) != reference["checkpoint_sha256"]:
        raise ValueError("checkpoint changed since M5")
    lstm, features, state = load_lstm(lstm_path)
    transformer, other_features, other_state = load_transformer(transformer_path)
    if features.state() != other_features.state() or state["config"]["batch_size"] != other_state["config"]["batch_size"]:
        raise ValueError("inference settings differ")
    travel = TravelTimes()

    def training_stream():
        for sample in read_samples(data_dir / "train.jsonl.gz", "train"):
            travel.observe_train(sample)
            yield sample

    LOGGER.info("Fitting train-only HA and deduplicated directed travel times")
    ha = HistoricalAverage().fit(training_stream())
    if ha.fit_samples != reference["training"]["m2_manifest"]["sample_counts"]["train"]:
        raise ValueError("train count differs")
    travel.finalize()
    write_manifest(travel.report(), output_dir / "travel_times.json")
    splits = {}
    example_rows = []
    for split in ("val", "test"):
        LOGGER.info("Inferring fixed models on %s", split)
        samples = list(read_samples(data_dir / f"{split}.jsonl.gz", split))
        if len(samples) != reference["splits"][split]["samples"]["all"]:
            raise ValueError("evaluation sample count differs")
        numeric, categorical, _ = tensors(samples, features)
        actual = np.asarray([[item["cars_percent"] for item in sample["targets"]] for sample in samples], dtype=np.float64)
        current = np.asarray([sample["inputs"][-1]["cars_percent"] for sample in samples], dtype=np.float64)
        predictions = {name: np.empty_like(actual) for name in MODELS}
        size = state["config"]["batch_size"]
        with torch.inference_mode():
            for start in range(0, len(samples), size):
                batch = samples[start:start + size]
                predictions["current_min"][start:start + size] = np.asarray([persistence(sample) for sample in batch])
                predictions["historical_average"][start:start + size] = np.asarray([ha.predict(sample)[0] for sample in batch])
                for name, model, predict in (("lstm", lstm, predict_lstm), ("transformer", transformer, predict_transformer)):
                    predictions[name][start:start + size] = predict(model, features, numeric[start:start + size], categorical[start:start + size]).double().numpy()
        # Confirm identical forecasting conditions before comparing decisions.
        for name in MODELS:
            source = "persistence" if name == "current_min" else name
            error = predictions[name] - actual
            expected = reference["splits"][split]["metrics"]["all"][source]["overall"]["all"]
            if abs(float(np.abs(error).mean()) - expected["mae"]) > 1e-8 or abs(float(np.sqrt(np.square(error).mean())) - expected["rmse"]) > 1e-8:
                raise ValueError("forecast errors differ from preserved M5")
        weights = np.zeros((len(samples), 5))
        paths, supported, unsupported = [], np.ones(len(samples), dtype=bool), []
        for index, sample in enumerate(samples):
            try:
                path, times = travel.path_and_seconds({"inputs": sample["inputs"]})
                if path[1:] != [item["current_station"] for item in sample["targets"]]:
                    raise ValueError("train-derived path differs from actual station chain")
                weights[index] = times
                paths.append(path)
            except (ValueError, KeyError) as error:
                supported[index] = False
                paths.append([])
                unsupported.append({"sample_id": sample["sample_id"], "reason": str(error)})
        valid = np.flatnonzero(supported)
        samples = [samples[index] for index in valid]
        paths = [paths[index] for index in valid]
        actual, current, weights = actual[valid], current[valid], weights[valid]
        predictions = {name: value[valid] for name, value in predictions.items()}
        if not samples:
            raise ValueError("no supported journeys")
        days = np.asarray([sample["service_date"] for sample in samples])
        runs = np.asarray([sample["run_id"] for sample in samples])
        scopes = {"all": np.ones(len(samples), dtype=bool),
                  "pilot": np.asarray([path == list(PILOT_STATIONS) for path in paths]),
                  "nonzero_window": np.asarray([all(value > 0 for item in sample["inputs"] + sample["targets"] for value in item["cars_percent"]) for sample in samples])}
        routes = np.asarray(["→".join(path) for path in paths])
        headings = np.asarray([direction(tuple(path), travel.order) for path in paths])
        hours = np.asarray([sample["prediction_time_seconds"] // 3600 for sample in samples])
        variants = {}
        LOGGER.info("Scoring 1..5 station journeys, mapping/weight sensitivities and subsets on %s", split)
        for variant in config["variants"]:
            variants[variant] = {}
            proxy_actual = actual if variant != "left_train_time" else np.concatenate((current[:, None], actual[:, :4]), axis=1)
            proxy_predictions = predictions if variant != "left_train_time" else {
                name: np.concatenate((current[:, None], value[:, :4]), axis=1) for name, value in predictions.items()}
            for length in config["journey_lengths"]:
                dt = np.ones((len(samples), length)) if variant == "right_equal_time" else weights[:, :length]
                actual_scores, _ = car_scores(proxy_actual[:, :length], dt)
                predicted_scores, choices, mae, mse = {}, {}, {}, {}
                for name in MODELS:
                    predicted_scores[name], peaks = car_scores(proxy_predictions[name][:, :length], dt)
                    choices[name] = choose_cars(predicted_scores[name], peaks, config["tie_tolerance"])
                    error = predictions[name][:, :length] - actual[:, :length]
                    mae[name] = np.abs(error).mean(axis=(1, 2))
                    mse[name] = np.square(error).mean(axis=(1, 2))
                groups = {scope: summarize(mask, days, runs, actual_scores, predicted_scores, choices, mae, mse, config,
                                          confidence=length == 5) for scope, mask in scopes.items()}
                variants[variant][str(length)] = groups
                if variant == config["primary_variant"] and length == 5:
                    route_groups = {key: summarize(routes == key, days, runs, actual_scores, predicted_scores, choices, mae, mse, config)
                                    for key in sorted(set(routes))}
                    direction_groups = {key: summarize(headings == key, days, runs, actual_scores, predicted_scores, choices, mae, mse, config, True)
                                        for key in sorted(set(headings))}
                    hour_groups = {str(key): summarize(hours == key, days, runs, actual_scores, predicted_scores, choices, mae, mse, config)
                                   for key in sorted(set(hours))}
                    oracle = actual_scores.min(axis=1)
                    all_regret = {name: actual_scores[np.arange(len(samples)), choices[name] - 1] - oracle for name in MODELS}
                    with gzip.open(output_dir / f"{split}_journeys.jsonl.gz", "wt", encoding="utf-8", newline="\n") as stream:
                        for index, sample in enumerate(samples):
                            record = {"sample_id": sample["sample_id"], "run_id": sample["run_id"], "service_date": sample["service_date"],
                                      "path": paths[index], "train_expected_segment_seconds": weights[index].tolist(),
                                      "actual_car_scores": actual_scores[index].tolist(), "oracle_exposure": float(oracle[index]),
                                      "models": {name: {"recommended_car": int(choices[name][index]),
                                                        "predicted_car_scores": predicted_scores[name][index].tolist(),
                                                        "actual_exposure": float(actual_scores[index, choices[name][index] - 1]),
                                                        "regret": float(all_regret[name][index]),
                                                        "top1": bool(all_regret[name][index] <= config["tie_tolerance"]),
                                                        "forecast_mae": float(mae[name][index])} for name in MODELS}}
                            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                            if split == "test" and len(example_rows) < 2:
                                da = mae["transformer"][index] - mae["lstm"][index]
                                dr = all_regret["transformer"][index] - all_regret["lstm"][index]
                                if da * dr < 0 and abs(dr) > config["tie_tolerance"]:
                                    record["selection"] = "first encountered MAE/Regret order reversal, illustrative not representative"
                                    example_rows.append(record)
        splits[split] = {"input_samples": len(supported), "supported_samples": len(samples), "unsupported": unsupported,
                         "variants": variants, "primary_5station_routes": route_groups,
                         "primary_5station_directions": direction_groups, "primary_5station_hours": hour_groups}
    result = {"schema_version": 1, "task": "research_observed_journey_recommendation", "unit": "percentage_points",
              "config": config, "input_sha256": hashes, "reference_sha256": fingerprint(reference_path),
              "checkpoint_sha256": {"lstm": fingerprint(lstm_path), "transformer": fingerprint(transformer_path)},
              "source_sha256": {name: fingerprint(Path(__file__).resolve().parents[1] / name)
                                for name in ("recommendation/journey.py", "evaluation/recommendations.py")},
              "travel_times": travel.report(), "splits": splits, "order_reversal_examples": example_rows,
              "protocol": {"decision": "one car chosen before the journey; no later car switching",
                           "primary_proxy": "future observation h represents segment ending at station h; not provider-verified",
                           "left_proxy": "current observation then future observations 1..H-1 represent segment starts",
                           "time_weights": "same train-only expected directed travel times for prediction and actual exposure; actual future timestamps never used",
                           "top1": "any actual minimum mean exposure car counts as correct within fixed numerical tolerance",
                           "tie_break": "mean exposure, then maximum predicted segment crowding, then lowest car number",
                           "zero_sensitivity": "same fixed models; exclude complete M2 windows containing any zero in all 3 inputs and 5 targets",
                           "forecast_errors": "always original future 1..H errors even for left proxy sensitivity",
                           "exposure_reduction": "100*(mean current-choice actual exposure - mean method actual exposure)/mean current-choice actual exposure",
                           "uncertainty": "paired date cluster percentile bootstrap; exploratory, overlapping windows, one training seed, no multiplicity correction",
                           "selection": "model checkpoints fixed by M4/M5 validation; no recommendation rule chosen on test",
                           "scope": "lengths 1..5 on the same M2 complete 5-future windows, not all possible short journeys"}}
    write_manifest(result, output_dir / "evaluation.json")
    rows = []
    for split, values in splits.items():
        for variant, lengths in values["variants"].items():
            for length, groups in lengths.items():
                for scope, stats in groups.items():
                    for name, metrics in stats["models"].items():
                        rows.append({"split": split, "variant": variant, "journey_stations": length, "scope": scope,
                                     "samples": stats["samples"], "runs": stats["runs"], "dates": stats["dates"], "model": name,
                                     **{key: value for key, value in metrics.items() if not isinstance(value, list)}})
    write_csv(rows, output_dir / "summary.csv")
    rows = []
    for split, values in splits.items():
        for route, stats in values["primary_5station_routes"].items():
            for name, metrics in stats["models"].items():
                rows.append({"split": split, "route": route, "samples": stats["samples"], "runs": stats["runs"], "dates": stats["dates"],
                             "model": name, **{key: value for key, value in metrics.items() if not isinstance(value, list)}})
    write_csv(rows, output_dir / "route_metrics.csv")
    return result
