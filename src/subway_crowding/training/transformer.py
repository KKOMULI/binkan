"""M5 training and hash-checked comparison with the preserved M3/M4 results."""

from __future__ import annotations

import copy
import json
import logging
import math
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from subway_crowding.datasets.build import write_manifest
from subway_crowding.evaluation.baselines import Metrics, fingerprint
from subway_crowding.ingestion.audit import PILOT_STATIONS
from subway_crowding.models.lstm import Features
from subway_crowding.models.transformer import TransformerForecast, predict_percent
from subway_crowding.training.lstm import configure, load_split, tensors

LOGGER = logging.getLogger(__name__)
ARCHITECTURE_KEYS = ("d_model", "nhead", "feedforward_size", "readout_size", "embedding_size", "dropout")
SHARED_KEYS = ("seed", "embedding_size", "batch_size", "max_epochs", "patience",
               "learning_rate", "weight_decay", "gradient_clip", "threads")
DATA_FILES = ("manifest.json", "train.jsonl.gz", "val.jsonl.gz", "test.jsonl.gz")


def make_model(station_count: int, config: dict[str, Any]) -> TransformerForecast:
    return TransformerForecast(station_count, **{key: config[key] for key in ARCHITECTURE_KEYS})


@torch.inference_mode()
def validation_mae(model: TransformerForecast, features: Features,
                   data: tuple[Tensor, Tensor, Tensor], batch_size: int) -> float:
    model.eval()
    numeric, categorical, targets = data
    error = 0.0
    for start in range(0, len(targets), batch_size):
        prediction = predict_percent(model, features, numeric[start:start + batch_size], categorical[start:start + batch_size])
        error += (prediction.double() - targets[start:start + batch_size].double()).abs().sum().item()
    return error / targets.numel()


def train(data_dir: Path, output_dir: Path, config: dict[str, Any]) -> Path:
    for key in (*SHARED_KEYS, *ARCHITECTURE_KEYS):
        if not isinstance(config[key], (int, float)) or not math.isfinite(config[key]):
            raise ValueError(f"non-finite or non-numeric config: {key}")
    if any(config[key] <= 0 for key in ("d_model", "nhead", "feedforward_size", "readout_size", "embedding_size",
                                       "batch_size", "max_epochs", "patience", "learning_rate", "gradient_clip", "threads")):
        raise ValueError("training sizes and rates must be positive")
    if not 0 <= config["dropout"] < 1 or config["weight_decay"] < 0:
        raise ValueError("invalid dropout or weight_decay")
    configure(config["seed"], config["threads"])
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["input_stations"] != 3 or manifest["future_stations"] != 5:
        raise ValueError("incompatible M2 manifest")
    LOGGER.info("Loading train and val; test is not read during Transformer training")
    training = load_split(data_dir, "train", manifest)
    features = Features.fit(training)
    train_data = tensors(training, features)
    del training
    validation = load_split(data_dir, "val", manifest)
    val_data = tensors(validation, features)
    del validation
    model = make_model(len(features.stations), config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(config["seed"])
    best_mae, best_epoch, stale = math.inf, 0, 0
    best_state = None
    history = []
    numeric, categorical, targets = train_data
    started = time.perf_counter()
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        permutation = torch.randperm(len(targets), generator=generator)
        loss_total = 0.0
        for indices in permutation.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            estimate = model(numeric[indices], categorical[indices])
            loss = torch.nn.functional.l1_loss(estimate, (targets[indices] - features.mean) / features.scale)
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            loss_total += loss.item() * len(indices)
        mae = validation_mae(model, features, val_data, config["batch_size"])
        if not math.isfinite(mae):
            raise ValueError("non-finite validation MAE")
        history.append({"epoch": epoch, "train_unclipped_mae": loss_total / len(targets) * features.scale,
                        "val_mae": mae})
        LOGGER.info("Epoch %02d train MAE %.4f val MAE %.4f", epoch, history[-1]["train_unclipped_mae"], mae)
        if mae < best_mae:
            best_mae, best_epoch, stale = mae, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= config["patience"]:
            LOGGER.info("Early stopping; best epoch %d", best_epoch)
            break
    checkpoint = {"schema_version": 1, "model_type": "research_transformer", "config": config,
                  "features": features.state(), "state_dict": best_state,
                  "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                  "best_epoch": best_epoch, "best_val_mae": best_mae, "history": history,
                  "selection": "minimum overall val MAE; test never used for selection",
                  "zero_policy": "retain all training labels and inputs; also score nonzero targets",
                  "output_rule": "inverse scalar standardization then clamp_min(0)",
                  "architecture": "1 pre-norm encoder layer; full attention over 3 observed station tokens; fixed sinusoidal positions; residual direct 5x10 head",
                  "m2_manifest": manifest,
                  "training_input_sha256": {name: fingerprint(data_dir / name) for name in DATA_FILES[:3]},
                  "source_sha256": {name: fingerprint(Path(__file__).resolve().parents[1] / name)
                                    for name in ("models/lstm.py", "training/lstm.py", "models/transformer.py", "training/transformer.py")},
                  "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                                  "numpy": np.__version__, "platform": platform.platform(), "device": "cpu",
                                  "deterministic_algorithms": True},
                  "training_seconds": time.perf_counter() - started}
    path = output_dir / "best.pt"
    torch.save(checkpoint, path)
    write_manifest({key: value for key, value in checkpoint.items() if key != "state_dict"}, output_dir / "training.json")
    return path


def load_checkpoint(path: Path) -> tuple[TransformerForecast, Features, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["model_type"] != "research_transformer" or checkpoint["schema_version"] != 1:
        raise ValueError("incompatible research Transformer checkpoint")
    config = checkpoint["config"]
    configure(config["seed"], config["threads"])
    features = Features(**checkpoint["features"])
    model = make_model(len(features.stations), config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, features, checkpoint


def comparison_references(hashes: dict[str, str], checkpoint: dict[str, Any], baseline_path: Path,
                          lstm_evaluation_path: Path, lstm_checkpoint_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    lstm = json.loads(lstm_evaluation_path.read_text(encoding="utf-8"))
    for name, report in (("baseline", baseline), ("LSTM", lstm)):
        if report["input_sha256"] != hashes or report["task"] != "research_observed_3_to_5" or report["unit"] != "percentage_points":
            raise ValueError(f"{name} task, unit or data hashes do not match")
    if lstm["checkpoint_sha256"] != fingerprint(lstm_checkpoint_path):
        raise ValueError("LSTM checkpoint differs from its evaluation")
    if lstm["baseline_sha256"] != fingerprint(baseline_path):
        raise ValueError("LSTM evaluation used a different baseline report")
    if lstm["training"]["model_type"] != "research_lstm" or lstm["training"]["features"] != checkpoint["features"]:
        raise ValueError("LSTM model type or train-only feature transformation differs")
    for key in SHARED_KEYS:
        if lstm["training"]["config"][key] != checkpoint["config"][key]:
            raise ValueError(f"LSTM/Transformer shared training setting differs: {key}")
    for key in ("zero_policy", "output_rule", "selection"):
        if lstm["training"][key] != checkpoint[key]:
            raise ValueError(f"LSTM/Transformer evaluation protocol differs: {key}")
    for split in ("val", "test"):
        for scope in ("all", "pilot"):
            if baseline["splits"][split]["samples"].get(scope, 0) != lstm["splits"][split]["samples"].get(scope, 0):
                raise ValueError("reference sample counts differ")
            for name in ("persistence", "historical_average"):
                if baseline["splits"][split]["metrics"][scope][name] != lstm["splits"][split]["metrics"][scope][name]:
                    raise ValueError("LSTM and baseline reference metrics differ")
    return baseline, lstm


@torch.inference_mode()
def evaluate_checkpoint(checkpoint_path: Path, data_dir: Path, output_path: Path,
                        baseline_path: Path | None = None, lstm_evaluation_path: Path | None = None,
                        lstm_checkpoint_path: Path | None = None) -> dict[str, Any]:
    model, features, checkpoint = load_checkpoint(checkpoint_path)
    for name, expected in checkpoint["training_input_sha256"].items():
        if fingerprint(data_dir / name) != expected:
            raise ValueError(f"dataset changed since training: {name}")
    hashes = {name: fingerprint(data_dir / name) for name in DATA_FILES}
    references = (baseline_path, lstm_evaluation_path, lstm_checkpoint_path)
    if any(path is not None for path in references) and not all(path is not None for path in references):
        raise ValueError("provide all three comparison reference paths")
    baseline = lstm = None
    if all(path is not None for path in references):
        baseline, lstm = comparison_references(hashes, checkpoint, *references)
    splits = {}
    for split in ("val", "test"):
        LOGGER.info("Evaluating selected Transformer on %s", split)
        samples = load_split(data_dir, split, checkpoint["m2_manifest"])
        numeric, categorical, _ = tensors(samples, features)
        metrics = {scope: Metrics() for scope in ("all", "pilot")}
        counts = {"all": len(samples), "pilot": 0}
        size = checkpoint["config"]["batch_size"]
        for start in range(0, len(samples), size):
            predictions = predict_percent(model, features, numeric[start:start + size], categorical[start:start + size]).tolist()
            for sample, prediction in zip(samples[start:start + size], predictions, strict=True):
                metrics["all"].add(sample, prediction)
                if [sample["origin_station"], *[item["current_station"] for item in sample["targets"]]] == list(PILOT_STATIONS):
                    counts["pilot"] += 1
                    metrics["pilot"].add(sample, prediction)
        if counts["pilot"] != checkpoint["m2_manifest"]["pilot_sample_counts"][split]:
            raise ValueError("pilot sample count differs from manifest")
        splits[split] = {"samples": counts, "runs": len({sample["run_id"] for sample in samples}),
                         "metrics": {scope: {"transformer": value.report()} for scope, value in metrics.items()}}
        if baseline is not None and lstm is not None:
            if counts != lstm["splits"][split]["samples"]:
                raise ValueError("evaluated sample counts differ from LSTM reference")
            for scope in metrics:
                for name in ("persistence", "historical_average"):
                    splits[split]["metrics"][scope][name] = baseline["splits"][split]["metrics"][scope][name]
                splits[split]["metrics"][scope]["lstm"] = lstm["splits"][split]["metrics"][scope]["lstm"]
    ranking = {scope: sorted(({"model": name, "val_mae": values["overall"]["all"]["mae"]}
                              for name, values in models.items() if values["overall"].get("all", {}).get("mae") is not None),
                             key=lambda x: x["val_mae"])
               for scope, models in splits["val"]["metrics"].items()}
    result = {"schema_version": 1, "task": "research_observed_3_to_5", "unit": "percentage_points",
              "checkpoint_sha256": fingerprint(checkpoint_path), "input_sha256": hashes,
              "training": {key: value for key, value in checkpoint.items() if key != "state_dict"},
              "reference_sha256": {"baseline": fingerprint(baseline_path),
                                   "lstm_evaluation": fingerprint(lstm_evaluation_path),
                                   "lstm_checkpoint": fingerprint(lstm_checkpoint_path)} if lstm is not None else {},
              "reference_lstm_training": lstm["training"] if lstm is not None else None,
              "validation_ranking": ranking, "splits": splits}
    write_manifest(result, output_path)
    return result
