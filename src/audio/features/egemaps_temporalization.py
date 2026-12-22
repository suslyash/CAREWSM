#!/usr/bin/env python3
"""Bounded, TRAIN-only real eGeMAPS inference with the pinned MantisV2 model."""

from __future__ import annotations

from bisect import bisect_left
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

CHECKPOINT_REVISION = "99fe0f548960e272fbfa4b82fd9b5b5956779dfd"
EXPECTED_MODEL_SHA256 = (
    "49d46d9a49cccdc87c46f4e0088fa52c0a6ef7eb4c13de5cc9815426b7b17ab1"
)
WINDOW_SECONDS = 1.0
WINDOW_HOP_SECONDS = 0.5
NOMINAL_HOP_SECONDS = 0.01
TIMESTAMP_TOLERANCE = 1e-6
MIN_CONSECUTIVE_FRAMES = 95


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def parse_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite artifact value")

    return result


def artifact_frames(
    path: Path, channels: list[str], validator: Any
) -> tuple[list[dict[str, Any]], int, list[str]]:
    rows = read_csv(path)
    required = set(validator.REQUIRED_METADATA) | set(channels)
    if not rows or set(rows[0]) != required:
        raise ValueError("unexpected eGeMAPS schema")

    parsed: list[dict[str, Any]] = []
    for row in rows:
        item = {
            name: parse_float(row[name]) for name in validator.REQUIRED_METADATA[1:]
        }
        item["turn_id"] = row["turn_id"]
        item["values"] = np.asarray(
            [parse_float(row[channel]) for channel in channels], dtype=np.float32
        )
        parsed.append(item)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in parsed:
        grouped[item["turn_id"]].append(item)

    retained: list[dict[str, Any]] = []
    excluded = 0
    exclusion_reasons: list[str] = []
    for frames in grouped.values():
        ordered = sorted(frames, key=lambda item: item["frame_start_sec"])
        boundary = [
            item
            for item in ordered
            if item["frame_start_sec"] < item["turn_start_sec"] - TIMESTAMP_TOLERANCE
            or item["frame_end_sec"] > item["turn_end_sec"] + TIMESTAMP_TOLERANCE
        ]
        for item in boundary:
            excess = item["frame_end_sec"] - item["turn_end_sec"]
            permitted = (
                len(boundary) == 1
                and item is ordered[-1]
                and item["frame_start_sec"]
                <= item["turn_end_sec"] + TIMESTAMP_TOLERANCE
                and excess > TIMESTAMP_TOLERANCE
                and excess <= 1 / 16000 + TIMESTAMP_TOLERANCE
            )
            if permitted:
                excluded += 1
                exclusion_reasons.append("excluded_terminal_out_of_turn_1sample")
            else:
                raise ValueError("unapproved boundary frame reached temporalization")

        boundary_ids = {id(item) for item in boundary}
        retained.extend(item for item in ordered if id(item) not in boundary_ids)

    return retained, excluded, exclusion_reasons


def consecutive_runs(frames: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    runs: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for frame in frames:
        if not current:
            current = [frame]
            continue

        delta = frame["frame_start_sec"] - current[-1]["frame_start_sec"]
        if abs(delta - NOMINAL_HOP_SECONDS) <= TIMESTAMP_TOLERANCE:
            current.append(frame)
        else:
            runs.append(current)
            current = [frame]

    if current:
        runs.append(current)

    return runs


def interpolate_window(
    frames: list[dict[str, Any]],
    indices: list[int],
    channels: int,
    start: float,
    end: float,
) -> dict[str, Any]:
    selected = [frames[index] for index in indices]
    source_times = np.asarray(
        [frame["frame_start_sec"] for frame in selected], dtype=np.float64
    )
    target_times = np.linspace(source_times[0], source_times[-1], 512)
    values = np.stack([frame["values"] for frame in selected], axis=0)
    interpolated = np.vstack(
        [
            np.interp(target_times, source_times, values[:, channel])
            for channel in range(channels)
        ]
    ).astype(np.float32)
    return {
        "start_sec": start,
        "end_sec": end,
        "source_frame_count": len(selected),
        "source_start_sec": float(source_times[0]),
        "source_end_sec": float(source_times[-1]),
        "tensor": interpolated,
    }


def longest_consecutive_run(
    frames: list[dict[str, Any]], left: int, right: int
) -> list[int]:
    best: list[int] = []
    current: list[int] = []
    for index in range(left, right):
        if not current:
            current = [index]
            continue

        delta = frames[index]["frame_start_sec"] - frames[index - 1]["frame_start_sec"]
        if abs(delta - NOMINAL_HOP_SECONDS) <= TIMESTAMP_TOLERANCE:
            current.append(index)
        else:
            if len(current) > len(best):
                best = current

            current = [index]

    if len(current) > len(best):
        best = current

    return best


def temporalize(frames: list[dict[str, Any]], channels: int) -> list[dict[str, Any]]:
    by_turn: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame in frames:
        by_turn[frame["turn_id"]].append(frame)

    selected_windows: list[dict[str, Any]] = []
    for turn_frames in by_turn.values():
        ordered = sorted(turn_frames, key=lambda item: item["frame_start_sec"])
        turn_start = ordered[0]["turn_start_sec"]
        turn_end = ordered[0]["turn_end_sec"]
        starts = [frame["frame_start_sec"] for frame in ordered]
        index = 0
        first: dict[str, Any] | None = None
        last: dict[str, Any] | None = None
        while (
            turn_start + index * WINDOW_HOP_SECONDS + WINDOW_SECONDS
            <= turn_end + TIMESTAMP_TOLERANCE
        ):
            start = turn_start + index * WINDOW_HOP_SECONDS
            end = start + WINDOW_SECONDS
            left = bisect_left(starts, start - TIMESTAMP_TOLERANCE)
            right = bisect_left(starts, end - TIMESTAMP_TOLERANCE)
            while (
                left < right
                and ordered[left]["frame_end_sec"] > end + TIMESTAMP_TOLERANCE
            ):
                left += 1

            while (
                right > left
                and ordered[right - 1]["frame_end_sec"] > end + TIMESTAMP_TOLERANCE
            ):
                right -= 1

            run = longest_consecutive_run(ordered, left, right)
            if len(run) >= MIN_CONSECUTIVE_FRAMES:
                window = interpolate_window(ordered, run, channels, start, end)
                if first is None:
                    first = window

                last = window

            index += 1

        if first is not None:
            selected_windows.append(first)
            if last is not first:
                selected_windows.append(last)

    selected_windows.sort(key=lambda window: (window["start_sec"], window["end_sec"]))
    if len(selected_windows) <= 2:
        return selected_windows

    return [selected_windows[0], selected_windows[-1]]
