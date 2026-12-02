"""Read-only quality audit for the Seoul Metro Line 4 nested ZIP dataset."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

EXPECTED_HEADER = (
    "운행일자",
    "요일구분",
    "측정시각",
    "편성번호",
    "호차",
    "현재역",
    "다음역",
    "혼잡도",
)
PILOT_STATIONS = ("숙대입구", "삼각지", "신용산", "이촌", "동작", "총신대입구")
MAX_ADJACENT_GAP_SECONDS = 20 * 60


@dataclass(slots=True)
class Snapshot:
    cars: dict[int, float]

    @property
    def complete(self) -> bool:
        return set(self.cars) == set(range(1, 11))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seconds(value: str) -> int:
    parts = value.split(":")
    if len(parts) != 3:
        raise ValueError("time must have three components")
    hour, minute, second = (int(part) for part in parts)
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        raise ValueError("time component out of range")
    return hour * 3600 + minute * 60 + second


def _parse_row(row: list[str]) -> tuple[str, str, int, str, int, str, str, float]:
    if len(row) != len(EXPECTED_HEADER):
        raise ValueError("column count")
    service_date, weekday, time, formation, car, current, following, crowding = row
    date.fromisoformat(service_date)
    second = _seconds(time)
    car_number = int(car)
    if not 1 <= car_number <= 10:
        raise ValueError("car number outside 1..10")
    if not formation or not current or not following:
        raise ValueError("empty train or station field")
    if not crowding.endswith("%"):
        raise ValueError("crowding has no percent unit")
    value = float(crowding[:-1])
    if not 0 <= value <= 300:
        raise ValueError("crowding outside 0..300 percent")
    return service_date, weekday, second, formation, car_number, current, following, value


def _connected(first: tuple[int, str, str, bool], second: tuple[int, str, str, bool]) -> bool:
    gap = second[0] - first[0]
    return first[2] == second[1] and 0 < gap <= MAX_ADJACENT_GAP_SECONDS


def _window_counts(snapshots: dict[tuple[str, str, int, str, str], Snapshot]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[tuple[int, str, str, bool]]] = defaultdict(list)
    for (service_date, formation, second, current, following), snapshot in snapshots.items():
        groups[(service_date, formation)].append((second, current, following, snapshot.complete))

    all_horizons: Counter[int] = Counter()
    pilot_horizons: Counter[int] = Counter()
    pilot_dates: dict[int, set[str]] = defaultdict(set)
    adjacent_links = 0
    gaps: list[int] = []
    for (service_date, _), observations in groups.items():
        observations.sort()
        for index, observation in enumerate(observations):
            if index + 1 < len(observations) and _connected(observation, observations[index + 1]):
                adjacent_links += 1
                gaps.append(observations[index + 1][0] - observation[0])
            if not observation[3]:
                continue
            is_pilot_start = observation[1:3] == PILOT_STATIONS[:2]
            for horizon in range(1, 6):
                next_index = index + horizon
                if next_index >= len(observations):
                    break
                previous = observations[next_index - 1]
                future = observations[next_index]
                if not future[3] or not _connected(previous, future):
                    break
                all_horizons[horizon] += 1
                if is_pilot_start and future[1] == PILOT_STATIONS[horizon]:
                    pilot_horizons[horizon] += 1
                    pilot_dates[horizon].add(service_date)
                else:
                    is_pilot_start = False

    gaps.sort()
    return {
        "date_formation_groups": len(groups),
        "adjacent_links": adjacent_links,
        "median_adjacent_gap_seconds": gaps[len(gaps) // 2] if gaps else None,
        "complete_windows_by_horizon": {str(h): all_horizons[h] for h in range(1, 6)},
        "pilot_station_sequence": list(PILOT_STATIONS),
        "pilot_complete_windows_by_horizon": {str(h): pilot_horizons[h] for h in range(1, 6)},
        "pilot_dates_by_horizon": {str(h): len(pilot_dates[h]) for h in range(1, 6)},
    }


def audit_archive(path: Path) -> dict[str, Any]:
    """Audit nested ZIP contents without extracting or changing the source file."""
    if not path.is_file():
        raise FileNotFoundError(path)

    snapshots: dict[tuple[str, str, int, str, str], Snapshot] = {}
    issue_counts: Counter[str] = Counter()
    car_count_distribution: Counter[int] = Counter()
    dates: set[str] = set()
    formations: set[str] = set()
    stations: set[str] = set()
    per_csv: list[dict[str, Any]] = []
    rows = 0
    valid_rows = 0
    duplicate_car_keys = 0
    min_value: float | None = None
    max_value: float | None = None
    zero_values = 0

    with zipfile.ZipFile(path) as outer:
        nested_files = [item for item in outer.infolist() if item.filename.lower().endswith(".zip")]
        if not nested_files:
            raise ValueError("no nested ZIP files")
        for nested in nested_files:
            LOGGER.info("Reading nested archive: %s", nested.filename)
            with zipfile.ZipFile(io.BytesIO(outer.read(nested))) as inner:
                csv_files = [item for item in inner.infolist() if item.filename.lower().endswith(".csv")]
                if not csv_files:
                    raise ValueError(f"no CSV in nested archive: {nested.filename}")
                for csv_info in csv_files:
                    csv_rows = 0
                    with io.TextIOWrapper(inner.open(csv_info), encoding="utf-8-sig", newline="") as stream:
                        reader = csv.reader(stream)
                        header = tuple(next(reader, ()))
                        if header != EXPECTED_HEADER:
                            raise ValueError(f"unexpected CSV header in {csv_info.filename}: {header}")
                        for row in reader:
                            rows += 1
                            csv_rows += 1
                            try:
                                service_date, _, second, formation, car, current, following, value = _parse_row(row)
                            except (ValueError, OverflowError) as exc:
                                issue_counts[str(exc)] += 1
                                continue
                            valid_rows += 1
                            dates.add(service_date)
                            formations.add(formation)
                            stations.add(current)
                            min_value = value if min_value is None else min(min_value, value)
                            max_value = value if max_value is None else max(max_value, value)
                            zero_values += value == 0
                            key = (service_date, formation, second, current, following)
                            snapshot = snapshots.setdefault(key, Snapshot(cars={}))
                            if car in snapshot.cars:
                                duplicate_car_keys += 1
                            snapshot.cars[car] = value
                    per_csv.append({"nested_zip": nested.filename, "csv": csv_info.filename, "rows": csv_rows})

    for snapshot in snapshots.values():
        car_count_distribution[len(snapshot.cars)] += 1
    complete_snapshots = sum(snapshot.complete for snapshot in snapshots.values())
    return {
        "source_file": path.name,
        "source_bytes": path.stat().st_size,
        "source_sha256": _sha256(path),
        "schema": list(EXPECTED_HEADER),
        "nested_zip_count": len(nested_files),
        "csv_files": per_csv,
        "rows": rows,
        "valid_rows": valid_rows,
        "invalid_rows_by_reason": dict(issue_counts),
        "date_count": len(dates),
        "min_date": min(dates) if dates else None,
        "max_date": max(dates) if dates else None,
        "formation_count": len(formations),
        "current_station_count": len(stations),
        "snapshot_count": len(snapshots),
        "complete_ten_car_snapshots": complete_snapshots,
        "complete_ten_car_rate": round(complete_snapshots / len(snapshots), 6) if snapshots else None,
        "car_count_distribution": {str(k): v for k, v in sorted(car_count_distribution.items())},
        "duplicate_car_keys": duplicate_car_keys,
        "crowding_percent_min": min_value,
        "crowding_percent_max": max_value,
        "crowding_percent_zero_rows": zero_values,
        "continuity_preview": _window_counts(snapshots),
        "notes": [
            "A snapshot is keyed by date, formation, time, current station, and next station.",
            "Continuity counts are overlapping candidate windows, not independent train runs.",
            "A candidate window requires all ten cars at every station and a next-to-current station match within 20 minutes.",
            "Train-run boundaries and segment-label semantics must be finalized in M2.",
        ],
    }


def write_report(report: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
