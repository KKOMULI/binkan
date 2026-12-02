"""Build dated, run-separated Line 4 forecasting windows from the official ZIP."""

from __future__ import annotations

import csv
import gzip
import io
import json
import logging
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from subway_crowding.ingestion.audit import (
    EXPECTED_HEADER,
    MAX_ADJACENT_GAP_SECONDS,
    PILOT_STATIONS,
    _parse_row,
    _sha256,
)

LOGGER = logging.getLogger(__name__)
INPUT_STATIONS = 3
FUTURE_STATIONS = 5


@dataclass(slots=True)
class Observation:
    date: str
    formation: str
    second: int
    current: str
    following: str
    cars: dict[int, float] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return len(self.cars) == 10 and set(self.cars) == set(range(1, 11))

    def as_window_item(self) -> dict[str, Any]:
        return {
            "time_seconds": self.second,
            "current_station": self.current,
            "next_station": self.following,
            "cars_percent": [self.cars[car] for car in range(1, 11)],
        }


def load_observations(path: Path) -> dict[tuple[str, str], list[Observation]]:
    """Read nested ZIPs; retain station snapshots, never extract the source."""
    snapshots: dict[tuple[str, str, int, str, str], Observation] = {}
    with zipfile.ZipFile(path) as outer:
        nested_files = [item for item in outer.infolist() if item.filename.lower().endswith(".zip")]
        if not nested_files:
            raise ValueError("no nested ZIP files")
        for nested in nested_files:
            LOGGER.info("Reading %s", nested.filename)
            with zipfile.ZipFile(io.BytesIO(outer.read(nested))) as inner:
                csv_files = [item for item in inner.infolist() if item.filename.lower().endswith(".csv")]
                if not csv_files:
                    raise ValueError(f"no CSV in {nested.filename}")
                for member in csv_files:
                    with io.TextIOWrapper(inner.open(member), encoding="utf-8-sig", newline="") as stream:
                        reader = csv.reader(stream)
                        if tuple(next(reader, ())) != EXPECTED_HEADER:
                            raise ValueError(f"unexpected CSV header: {member.filename}")
                        for row in reader:
                            date, _, second, formation, car, current, following, value = _parse_row(row)
                            key = (date, formation, second, current, following)
                            snapshot = snapshots.setdefault(
                                key, Observation(date, formation, second, current, following)
                            )
                            if car in snapshot.cars:
                                raise ValueError(f"duplicate car in snapshot: {key}, car {car}")
                            snapshot.cars[car] = value
    groups: dict[tuple[str, str], list[Observation]] = defaultdict(list)
    for observation in snapshots.values():
        groups[(observation.date, observation.formation)].append(observation)
    for observations in groups.values():
        observations.sort(key=lambda item: (item.second, item.current, item.following))
    return groups


def connected(previous: Observation, current: Observation) -> bool:
    gap = current.second - previous.second
    return (
        previous.date == current.date
        and previous.formation == current.formation
        and previous.following == current.current
        and current.following != previous.current
        and 0 < gap <= MAX_ADJACENT_GAP_SECONDS
    )


def segment_runs(observations: list[Observation]) -> list[list[Observation]]:
    """Split one date/formation into maximal directed station chains."""
    if not observations:
        return []
    runs: list[list[Observation]] = [[observations[0]]]
    for observation in observations[1:]:
        if connected(runs[-1][-1], observation):
            runs[-1].append(observation)
        else:
            runs.append([observation])
    return runs


def split_dates(dates: list[str]) -> dict[str, str]:
    """Chronological 42/9/10 split for this 61-day release."""
    ordered = sorted(set(dates))
    if len(ordered) != 61 or ordered[0] != "2026-06-01" or ordered[-1] != "2026-07-31":
        raise ValueError("expected the complete 61-day June-July 2026 release")
    return {date: "train" if index < 42 else "val" if index < 51 else "test" for index, date in enumerate(ordered)}


def build_dataset(source: Path, output_dir: Path) -> dict[str, Any]:
    """Write nonoverlapping-by-run chronological splits with 3-input/5-target windows."""
    groups = load_observations(source)
    split_of_date = split_dates([date for date, _ in groups])
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {split: output_dir / f"{split}.jsonl.gz" for split in ("train", "val", "test")}
    counts: Counter[str] = Counter()
    pilot_counts: Counter[str] = Counter()
    run_counts: Counter[str] = Counter()
    short_runs: Counter[str] = Counter()
    incomplete_windows: Counter[str] = Counter()
    date_counts: dict[str, set[str]] = defaultdict(set)
    run_ids: dict[str, set[str]] = defaultdict(set)
    writers = {split: gzip.open(path, "wt", encoding="utf-8", newline="\n") for split, path in paths.items()}
    try:
        for (date, formation), observations in sorted(groups.items()):
            split = split_of_date[date]
            date_counts[split].add(date)
            for run_number, run in enumerate(segment_runs(observations), start=1):
                run_id = f"{date}:{formation}:{run_number:04d}"
                run_ids[split].add(run_id)
                run_counts[split] += 1
                if len(run) < INPUT_STATIONS + FUTURE_STATIONS:
                    short_runs[split] += 1
                    continue
                for origin_index in range(INPUT_STATIONS - 1, len(run) - FUTURE_STATIONS):
                    window = run[origin_index - INPUT_STATIONS + 1 : origin_index + FUTURE_STATIONS + 1]
                    if not all(item.complete for item in window):
                        incomplete_windows[split] += 1
                        continue
                    inputs = window[:INPUT_STATIONS]
                    targets = window[INPUT_STATIONS:]
                    sample = {
                        "sample_id": f"{run_id}:{origin_index:04d}",
                        "run_id": run_id,
                        "split": split,
                        "service_date": date,
                        "formation": formation,
                        "origin_station": inputs[-1].current,
                        "prediction_time_seconds": inputs[-1].second,
                        "inputs": [item.as_window_item() for item in inputs],
                        "targets": [item.as_window_item() for item in targets],
                    }
                    writers[split].write(json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n")
                    counts[split] += 1
                    if [item.current for item in window[INPUT_STATIONS - 1 :]] == list(PILOT_STATIONS):
                        pilot_counts[split] += 1
    finally:
        for writer in writers.values():
            writer.close()

    if any(run_ids[left] & run_ids[right] for left, right in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise AssertionError("run identifier crosses a data split")
    if any(not counts[split] for split in paths):
        raise ValueError("an output split has no training windows")
    return {
        "source_file": source.name,
        "source_sha256": _sha256(source),
        "input_stations": INPUT_STATIONS,
        "future_stations": FUTURE_STATIONS,
        "split_date_ranges": {
            split: [min(date_counts[split]), max(date_counts[split]), len(date_counts[split])]
            for split in paths
        },
        "sample_counts": dict(counts),
        "pilot_sample_counts": {split: pilot_counts[split] for split in paths},
        "run_segment_counts": dict(run_counts),
        "short_run_counts": dict(short_runs),
        "incomplete_window_counts": dict(incomplete_windows),
        "output_files": {split: str(path) for split, path in paths.items()},
        "run_overlap_across_splits": False,
        "limitations": [
            "A run ID is inferred from date, formation, directed station continuity and a 20-minute gap rule.",
            "The same physical formation may occur on multiple dates; dates are kept in separate splits.",
            "Segment-label meaning of current station versus next station needs provider clarification.",
            "Only windows with all ten cars at all eight stations are retained.",
            "All outputs are historical offline samples, not live measurements.",
        ],
    }


def write_manifest(manifest: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
