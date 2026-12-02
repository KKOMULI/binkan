"""Train an independent small CPU LSTM; select by validation MAE only."""

from __future__ import annotations

import copy
import json
import logging
import math
import platform
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor

from subway_crowding.datasets.build import write_manifest
from subway_crowding.evaluation.baselines import Metrics, fingerprint, read_samples
from subway_crowding.ingestion.audit import PILOT_STATIONS
from subway_crowding.models.baselines import Sample
from subway_crowding.models.lstm import Features, LSTMForecast, predict_percent

LOGGER = logging.getLogger(__name__)


def configure(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def tensors(samples: Sequence[Sample], features: Features) -> tuple[Tensor, Tensor, Tensor]:
    encoded = [features.encode(sample) for sample in samples]
    return (torch.tensor([item[0] for item in encoded], dtype=torch.float32),
            torch.tensor([item[1] for item in encoded], dtype=torch.long),
            torch.tensor([[item["cars_percent"] for item in sample["targets"]]
                          for sample in samples], dtype=torch.float32))


def load_split(data_dir: Path, split: str, manifest: dict[str, Any]) -> list[Sample]:
    samples = list(read_samples(data_dir / f"{split}.jsonl.gz", split))
    if len(samples) != manifest["sample_counts"][split]:
        raise ValueError(f"{split} sample count differs from M2 manifest")
    return samples


@torch.inference_mode()
def validation_mae(model: LSTMForecast, features: Features,
                   data: tuple[Tensor, Tensor, Tensor], batch_size: int) -> float:
    model.eval()
    numeric, categorical, targets = data
    error = 0.0
    for start in range(0, len(targets), batch_size):
        prediction = predict_percent(model, features, numeric[start:start + batch_size], categorical[start:start + batch_size])
        error += (prediction.double() - targets[start:start + batch_size].double()).abs().sum().item()
    return error / targets.numel()


def train(data_dir: Path, output_dir: Path, config: dict[str, Any]) -> Path:
    if any(config[name] <= 0 for name in ("hidden_size", "embedding_size", "batch_size", "max_epochs", "patience", "learning_rate", "gradient_clip", "threads")):
        raise ValueError("training sizes and rates must be positive")
    configure(config["seed"], config["threads"])
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["input_stations"] != 3 or manifest["future_stations"] != 5:
        raise ValueError("incompatible M2 manifest")
    LOGGER.info("Loading train and val; test is not read during training")
    training = load_split(data_dir, "train", manifest)
    features = Features.fit(training)
    train_data = tensors(training, features)
    del training
    validation = load_split(data_dir, "val", manifest)
    val_data = tensors(validation, features)
    del validation
    model = LSTMForecast(len(features.stations), config["hidden_size"], config["embedding_size"])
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
            # Same scalar scale across cars, so normalized L1 equals raw MAE/scale.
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
    checkpoint = {"schema_version": 1, "model_type": "research_lstm", "config": config,
                  "features": features.state(), "state_dict": best_state,
                  "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                  "best_epoch": best_epoch, "best_val_mae": best_mae, "history": history,
                  "selection": "minimum overall val MAE; test never used for selection",
                  "zero_policy": "retain all training labels and inputs; also score nonzero targets",
                  "output_rule": "inverse scalar standardization then clamp_min(0)",
                  "m2_manifest": manifest,
                  "training_input_sha256": {name: fingerprint(data_dir / name) for name in
                                            ("manifest.json", "train.jsonl.gz", "val.jsonl.gz")},
                  "source_sha256": {name: fingerprint(Path(__file__).resolve().parents[1] / name)
                                    for name in ("models/lstm.py", "training/lstm.py")},
                  "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                                  "numpy": np.__version__, "platform": platform.platform(), "device": "cpu",
                                  "deterministic_algorithms": True},
                  "training_seconds": time.perf_counter() - started}
    path = output_dir / "best.pt"
    torch.save(checkpoint, path)
    write_manifest({key: value for key, value in checkpoint.items() if key != "state_dict"}, output_dir / "training.json")
    return path


def load_checkpoint(path: Path) -> tuple[LSTMForecast, Features, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["model_type"] != "research_lstm" or checkpoint["schema_version"] != 1:
        raise ValueError("incompatible research LSTM checkpoint")
    config = checkpoint["config"]
    configure(config["seed"], config["threads"])
    features = Features(**checkpoint["features"])
    model = LSTMForecast(len(features.stations), config["hidden_size"], config["embedding_size"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, features, checkpoint


@torch.inference_mode()
def evaluate_checkpoint(checkpoint_path: Path, data_dir: Path, output_path: Path,
                        baseline_path: Path | None = None) -> dict[str, Any]:
    model, features, checkpoint = load_checkpoint(checkpoint_path)
    for name, expected in checkpoint["training_input_sha256"].items():
        if fingerprint(data_dir / name) != expected:
            raise ValueError(f"dataset changed since training: {name}")
    hashes = {name: fingerprint(data_dir / name) for name in
              ("manifest.json", "train.jsonl.gz", "val.jsonl.gz", "test.jsonl.gz")}
    baseline = None
    if baseline_path is not None:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline["input_sha256"] != hashes or baseline["task"] != "research_observed_3_to_5":
            raise ValueError("baseline task or data hashes do not match")
    splits = {}
    for split in ("val", "test"):
        LOGGER.info("Evaluating selected checkpoint on %s", split)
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
                         "metrics": {scope: {"lstm": value.report()} for scope, value in metrics.items()}}
        if baseline is not None:
            for scope in metrics:
                for name in ("persistence", "historical_average"):
                    splits[split]["metrics"][scope][name] = baseline["splits"][split]["metrics"][scope][name]
    result = {"schema_version": 1, "task": "research_observed_3_to_5", "unit": "percentage_points",
              "checkpoint_sha256": fingerprint(checkpoint_path), "input_sha256": hashes,
              "training": {key: value for key, value in checkpoint.items() if key != "state_dict"},
              "baseline_sha256": fingerprint(baseline_path) if baseline_path else None, "splits": splits}
    write_manifest(result, output_path)
    return result
