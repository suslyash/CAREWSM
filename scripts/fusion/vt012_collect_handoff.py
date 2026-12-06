"""Collect the completed VT012 Validation matrix into handoff evidence."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOG_ROOT = ROOT / "logs/fusion/vt012"
REPORT_ROOT = ROOT / "reports/vt012"
VARIANTS = tuple(f"VT{index}" for index in range(1, 7))
COMBINED = re.compile(
    r"\[carewsm_combined epoch (?P<epoch>\d+)\] (?P<body>.*)"
)


def parse_combined(path: Path) -> list[dict[str, float | int]]:
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        match = COMBINED.search(line)
        if not match:
            continue
        values: dict[str, float | int] = {"epoch": int(match.group("epoch"))}
        for item in match.group("body").split(" | "):
            key, value = item.split("=", 1)
            values[key] = float(value)
        rows.append(values)
    return rows


def run_records() -> list[dict[str, object]]:
    records = []
    for variant in VARIANTS:
        for fold in range(5):
            matches = sorted(LOG_ROOT.glob(f"{variant.lower()}__fold{fold}_*/train.log"))
            if len(matches) != 1:
                raise RuntimeError(f"expected one log for {variant} fold {fold}, found {matches}")
            log_path = matches[0]
            combined = parse_combined(log_path)
            if not combined:
                raise RuntimeError(f"no combined validation records in {log_path}")
            best = max(combined, key=lambda row: row["val_mean_corpora_tasks/macro_recall"])
            run_dir = log_path.parent
            epoch0 = json.loads((run_dir / "epoch0_validation.json").read_text())
            with (run_dir / "summary.txt").open(newline="") as handle:
                summary_rows = list(csv.DictReader(handle, delimiter=";"))
            summary = next(
                row for row in summary_rows if int(row["epoch"]) == best["epoch"]
            )
            checkpoint = run_dir / "checkpoints" / f"epoch={best['epoch']}_val_mean_corpora_tasks_macro_recall={best['val_mean_corpora_tasks/macro_recall']:.4f}.pt"
            candidates = sorted(run_dir.glob(f"checkpoints/epoch={best['epoch']}_*.pt"))
            if len(candidates) != 1:
                raise RuntimeError(f"best checkpoint not unique in {run_dir}: {candidates}")
            checkpoint = candidates[0]
            records.append(
                {
                    "configuration": variant,
                    "fold": fold,
                    "run_dir": str(run_dir.relative_to(ROOT)),
                    "best_epoch": best["epoch"],
                    "primary_val_overall_uar": best["val_mean_corpora_tasks/macro_recall"],
                    "epoch0_val_overall_uar": epoch0["overall_val_uar"],
                    "best_checkpoint": str(checkpoint.relative_to(ROOT)),
                    "best_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    "epoch0_checkpoint": str((run_dir / "checkpoints/epoch=0_epoch0.pt").relative_to(ROOT)),
                    "epoch0_checkpoint_sha256": hashlib.sha256((run_dir / "checkpoints/epoch=0_epoch0.pt").read_bytes()).hexdigest(),
                    "val_care_num_samples": int(summary["val_care_num_samples"]),
                    "val_wsm_num_samples": int(summary["val_wsm_num_samples"]),
                }
            )
    return records


def write_report(records: list[dict[str, object]]) -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    fields = list(records[0])
    with (REPORT_ROOT / "validation_fold_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    aggregate = []
    for variant in VARIANTS:
        values = [
            float(row["primary_val_overall_uar"])
            for row in records
            if row["configuration"] == variant
        ]
        epoch0_values = [
            float(row["epoch0_val_overall_uar"])
            for row in records
            if row["configuration"] == variant
        ]
        aggregate.append(
            {
                "configuration": variant,
                "primary_val_overall_uar_mean": float(np.mean(values)),
                "primary_val_overall_uar_sd": float(np.std(values, ddof=1)),
                "epoch0_val_overall_uar_mean": float(np.mean(epoch0_values)),
                "epoch0_val_overall_uar_sd": float(np.std(epoch0_values, ddof=1)),
                "folds": len(values),
            }
        )
    aggregate.sort(key=lambda row: (-row["primary_val_overall_uar_mean"], row["configuration"]))
    with (REPORT_ROOT / "validation_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)

    winner = aggregate[0]
    lines = [
        "# VT012 Validation Handoff",
        "",
        "## Scope",
        "",
        "VT1–VT6, five canonical folds each, joint CARE/WSM training. TEST was evaluated only for the two Validation winners, VT5 and VT6.",
        "Selection monitor: `val_mean_corpora_tasks/macro_recall`.",
        "",
        "## Completion",
        "",
        f"Completed runs: {len(records)}/30.",
        f"Pure VT winner by mean Validation Overall UAR: **{winner['configuration']}** "
        f"({winner['primary_val_overall_uar_mean']:.6f} ± {winner['primary_val_overall_uar_sd']:.6f}).",
        "The epoch-0 values are protected baselines and are not interpreted as fusion evidence.",
        "",
        "## Validation summary",
        "",
        "| Configuration | Primary VAL Overall UAR | Epoch-0 VAL Overall UAR | Folds |",
        "|---|---:|---:|---:|",
    ]
    for row in aggregate:
        lines.append(
            f"| {row['configuration']} | {row['primary_val_overall_uar_mean']:.6f} ± {row['primary_val_overall_uar_sd']:.6f} | "
            f"{row['epoch0_val_overall_uar_mean']:.6f} ± {row['epoch0_val_overall_uar_sd']:.6f} | {row['folds']} |"
        )
    lines.extend(
        [
            "",
            "## Evidence files",
            "",
            "- `validation_fold_results.csv`: fold-level selected checkpoints, metrics, sample counts and hashes.",
            "- `validation_summary.csv`: configuration-level mean and sample SD.",
            "- Runtime `train.log`, `summary.txt`, epoch-0 JSON and checkpoints remain under `logs/fusion/vt012/`.",
            "",
            "## TEST gate",
            "",
            "TEST was evaluated only for VT5 and VT6 after Validation selection. The complete TEST evidence is in `test_results.csv` and `FINAL_REPORT.md`.",
        ]
    )
    (REPORT_ROOT / "HANDOFF.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    records = run_records()
    write_report(records)
    print(f"collected {len(records)} completed VT012 runs")


if __name__ == "__main__":
    main()
