"""Read canonical split and label metadata."""

import csv
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import Any

TARGETS = ("depression", "parkinson")
CORPORA = ("CARE", "WSM")


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read CSV rows in source order."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def parse_binary(value: str | None) -> float | None:
    """Read one observed binary label or preserve its absence."""
    if value is None or not value.strip():
        return None

    label = float(value)
    if label not in (0.0, 1.0):
        raise ValueError(f"Expected a binary label or an empty field, got {value!r}")

    return label


def canonical_samples(
    root: Path, corpus: str, fold: int
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield named populations and label-bearing records from canonical splits."""
    splits = root / "splits"
    if corpus == "CARE":
        paths = [splits / f"{name}.csv" for name in ("train", "dev", "test")]
    else:
        paths = [splits / "videos.csv"]

    records = {row["sample_id"]: row for path in paths for row in read_rows(path)}
    split_paths = {
        "train": splits / "folds" / f"fold_{fold}_train.csv",
        f"val_{corpus.lower()}": splits / "folds" / f"fold_{fold}_val.csv",
        f"test_{corpus.lower()}": splits / "test.csv",
    }
    profiles = {}
    seen = set()
    for population, path in split_paths.items():
        for row in read_rows(path):
            sample_id = row["sample_id"]
            if sample_id in seen:
                raise ValueError(f"Duplicate split sample {corpus}/{sample_id}")

            seen.add(sample_id)
            source = records[sample_id]
            for field in ("profile_id", "video_id", "label_id", "subgroup"):
                if row.get(field) and row[field] != source[field]:
                    raise ValueError(
                        f"Fold metadata mismatch for {corpus}/{sample_id}: {field}"
                    )

            profile_id = source["profile_id"]
            participant_id = source["participant_id"] if corpus == "WSM" else profile_id
            if not participant_id:
                raise ValueError(f"Missing participant identity for {corpus}/{sample_id}")

            if profiles.setdefault(participant_id, population) != population:
                raise ValueError(
                    f"Profile overlap across canonical splits: {corpus}/{profile_id}"
                )

            if corpus == "CARE":
                category = source["label_id"]
                if category not in {"CONTROL", "DEPRESSION", "PARKINSON"}:
                    raise ValueError(f"Unexpected CARE category: {category!r}")

                # CARE's official categories define disease-vs-rest tasks.  CONTROL
                # is therefore negative for both diseases; no clinical category is
                # treated as unobserved, unlike an empty WSM label field.
                targets = {
                    "depression": float(category == "DEPRESSION"),
                    "parkinson": float(category == "PARKINSON"),
                }
            else:
                targets = {
                    task: parse_binary(source[f"y_{task}"])
                    for task in TARGETS
                }

            yield population, {
                "corpus": corpus,
                "sample_id": sample_id,
                "profile_id": profile_id,
                "participant_id": participant_id,
                "video_id": source["video_id"],
                "label_id": source["label_id"],
                "subgroup": source["subgroup"],
                "targets": targets,
            }


def unavailable_artifacts(paths: dict[str, Path]) -> tuple[str, ...]:
    """Identify missing and empty files without inspecting TEST feature contents."""
    unavailable = []
    for name, path in paths.items():
        try:
            info = path.stat()
        except (FileNotFoundError, NotADirectoryError):
            unavailable.append(name)
            continue

        if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
            unavailable.append(name)

    return tuple(unavailable)


def training_positive_weights(
    context: Any | None, weighted_tasks: list[str]
) -> dict[str, float]:
    """Calculate negative-to-positive ratios from observed, eligible TRAIN labels."""
    if not set(weighted_tasks) <= {"depression", "parkinson"}:
        raise ValueError(f"Unknown tasks for class weighting: {weighted_tasks}")

    data = context.get("data.module") if context is not None else None
    if weighted_tasks and data is None:
        raise ValueError("Class weighting requires the configured training DataModule")

    weights = {}
    for task in TARGETS:
        weight = 1.0
        if task in weighted_tasks:
            labels = [record["targets"][task] for record in data.populations["train"]]
            positives = labels.count(1.0)
            negatives = labels.count(0.0)
            if not positives or not negatives:
                raise ValueError(
                    f"TRAIN requires both observed classes to weight {task}"
                )

            weight = negatives / positives

        weights[f"{task}_pos_weight"] = weight

    return weights
