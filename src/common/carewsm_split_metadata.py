"""Read canonical split and label metadata."""

import csv
from pathlib import Path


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
