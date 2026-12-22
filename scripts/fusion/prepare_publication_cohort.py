"""Freeze the original publication intersection from the historical availability audit."""

import argparse
import csv
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("availability", type=Path)
    parser.add_argument("cohort", type=Path)
    args = parser.parse_args()
    published_sources = {
        "audio_id1",
        "audio_id2",
        "audio_id4",
        "video_4",
        "text_id9",
        "text_id10",
    }
    available = {}
    with args.availability.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["source"] in published_sources and row["status"] == "valid":
                key = (row["corpus"], row["sample_id"], int(row["fold"]))
                available.setdefault(key, set()).add(row["source"])

    with args.cohort.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["corpus", "sample_id", "fold"])
        for identity, sources in sorted(available.items()):
            if sources == published_sources:
                writer.writerow(identity)
