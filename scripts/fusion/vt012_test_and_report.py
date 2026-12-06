"""Evaluate the two VT012 Validation winners on fixed CARE/WSM TEST."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

import chimera_plugin
from chimera_ml.core.config import ExperimentConfig
from chimera_ml.training.builders import (
    BuildContext,
    build_datamodule,
    build_loss,
    build_metrics,
    build_model,
    build_train_config,
)
from chimera_ml.training.trainer import Trainer
from chimera_ml.utils.seed import define_seed

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/vt012"
METRICS = (
    "macro_f1",
    "weighted_f1",
    "macro_recall",
    "weighted_recall",
    "patient_recall",
    "healthy_recall",
)


def evaluate(
    config_path: Path,
    checkpoint_path: Path,
    selected_epoch: int,
    selected_val_uar: float,
    checkpoint_kind: str,
) -> dict[str, Any]:
    config = ExperimentConfig.from_yaml(str(config_path))
    define_seed(int(config.get("seed", 0)))
    context = BuildContext(config=config, stage="eval")
    data = build_datamodule(config.section("data"), context=context)
    model = build_model(config.section("model"), context=context)
    loss = build_loss(config.section("loss"), context=context)
    metrics = build_metrics(config.get("metrics", []), context=context)
    train_config = build_train_config(config.section("train"))
    train_config.epochs = 1
    trainer = Trainer(
        model=model,
        loss_fn=loss,
        optimizer=None,
        metrics=metrics,
        config=train_config,
        callbacks=[],
    )
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    trainer.model.load_state_dict(state["model_state_dict"], strict=True)
    loaders = data.val_dataloader()
    if not isinstance(loaders, dict) or not {
        "test_care",
        "test_wsm",
    }.issubset(loaders):
        loaders = data.test_dataloader()
    loaders = {key: loaders[key] for key in ("test_care", "test_wsm")}
    result = trainer.evaluate(loaders)
    row: dict[str, Any] = {
        "configuration": config_path.stem.split("__")[0].upper(),
        "fold": int(config.section("data")["params"]["fold"]),
        "checkpoint_kind": checkpoint_kind,
        "selected_epoch": selected_epoch,
        "selected_val_overall_uar": selected_val_uar,
        "config": str(config_path.relative_to(ROOT)),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "provenance": "post-training inference on fixed TEST loaders",
    }
    for corpus in ("care", "wsm"):
        for task in ("depression", "parkinson"):
            for metric in METRICS:
                row[f"test_{corpus}_{task}_{metric}"] = result[
                    f"test_{corpus}/{task}/{metric}"
                ]
    for task in ("depression", "parkinson"):
        for metric in METRICS:
            row[f"test_average_{task}_{metric}"] = sum(
                row[f"test_{corpus}_{task}_{metric}"] for corpus in ("care", "wsm")
            ) / 2
    row["test_overall_uar"] = sum(
        row[f"test_{corpus}_{task}_macro_recall"]
        for corpus in ("care", "wsm")
        for task in ("depression", "parkinson")
    ) / 4
    return row


def write_report(rows: list[dict[str, Any]], validation: list[dict[str, str]]) -> None:
    with (REPORT / "test_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    primary = [row for row in rows if row["checkpoint_kind"] == "best_trained"]
    summary = []
    for configuration in ("VT5", "VT6"):
        values = [
            float(row["test_overall_uar"])
            for row in primary
            if row["configuration"] == configuration
        ]
        summary.append(
            {
                "configuration": configuration,
                "test_overall_uar_mean": sum(values) / len(values),
                "test_overall_uar_sd": float(torch.tensor(values).std(unbiased=True)),
                "folds": len(values),
            }
        )
    with (REPORT / "test_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    winner = max(summary, key=lambda row: (row["test_overall_uar_mean"], row["configuration"] == "VT5"))
    val_rows = {row["configuration"]: row for row in validation}
    lines = [
        "# VT012 Final Report",
        "",
        "## Scope and protocol",
        "",
        "VT1–VT6 were trained for five canonical joint CARE/WSM folds. TEST was evaluated only for the two Validation winners, VT5 and VT6, using each fold's best trained Validation checkpoint. Epoch-0 checkpoints are reported separately as protected baselines.",
        "",
        "## Validation selection",
        "",
        "| Configuration | VAL Overall UAR | TEST Overall UAR |",
        "|---|---:|---:|",
    ]
    for row in summary:
        val = val_rows[row["configuration"]]
        lines.append(
            f"| {row['configuration']} | {float(val['primary_val_overall_uar_mean']):.6f} ± {float(val['primary_val_overall_uar_sd']):.6f} | "
            f"{row['test_overall_uar_mean']:.6f} ± {row['test_overall_uar_sd']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Primary TEST six-metric aggregates",
            "",
            "| Configuration | Corpus | Task | Macro F1 | Weighted F1 | Macro Recall | Weighted Recall | Patient Recall | Healthy Recall |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for configuration in ("VT5", "VT6"):
        selected = [
            row
            for row in primary
            if row["configuration"] == configuration
        ]
        for corpus in ("care", "wsm"):
            for task in ("depression", "parkinson"):
                values = {
                    metric: sum(
                        float(row[f"test_{corpus}_{task}_{metric}"])
                        for row in selected
                    )
                    / len(selected)
                    for metric in METRICS
                }
                lines.append(
                    f"| {configuration} | {corpus.upper()} | {task} | "
                    + " | ".join(f"{values[metric]:.6f}" for metric in METRICS)
                    + " |"
                )
    lines.extend(
        [
            "",
            f"Primary TEST ranking: **{winner['configuration']}** ({winner['test_overall_uar_mean']:.6f} ± {winner['test_overall_uar_sd']:.6f}).",
            "This TEST ranking is descriptive evidence only; configuration selection was performed from Validation.",
            "",
            "## Protected epoch-0 results",
            "",
            "Epoch-0 results are stored in `test_results.csv` with `checkpoint_kind=epoch0` and are not interpreted as fusion improvement.",
            "",
            "## Evidence",
            "",
            "- `validation_fold_results.csv` and `validation_summary.csv`: complete Validation matrix.",
            "- `test_results.csv`: CARE/WSM/task six-metric TEST rows, averages, checkpoint hashes and provenance.",
            "- `test_summary.csv`: primary trained-checkpoint TEST aggregate.",
            "- Runtime logs and checkpoints remain under `logs/fusion/vt012/`.",
            "",
            "## Limitations",
            "",
            "Stored supervised representations and logits retain the repository's UNKNOWN/BLOCKED upstream provenance status. No claim of independent clinical generalization is made.",
        ]
    )
    (REPORT / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    chimera_plugin.register()
    validation = list(csv.DictReader((REPORT / "validation_summary.csv").open()))
    winners = sorted(
        validation,
        key=lambda row: float(row["primary_val_overall_uar_mean"]),
        reverse=True,
    )[:2]
    rows = []
    fold_results = list(csv.DictReader((REPORT / "validation_fold_results.csv").open()))
    for winner in winners:
        configuration = winner["configuration"]
        for fold_row in fold_results:
            if fold_row["configuration"] != configuration:
                continue
            config = ROOT / f"configs/fusion/vt012/{configuration.lower()}__fold{fold_row['fold']}.yaml"
            rows.append(
                evaluate(
                    config,
                    ROOT / fold_row["best_checkpoint"],
                    int(fold_row["best_epoch"]),
                    float(fold_row["primary_val_overall_uar"]),
                    "best_trained",
                )
            )
            rows.append(
                evaluate(
                    config,
                    ROOT / fold_row["epoch0_checkpoint"],
                    0,
                    float(fold_row["epoch0_val_overall_uar"]),
                    "epoch0",
                )
            )
    (REPORT / "test_selection.json").write_text(
        json.dumps({"validation_winners": winners, "test_authorized": True}, indent=2) + "\n"
    )
    write_report(rows, validation)
    print(f"evaluated {len(rows)} TEST checkpoints for {len(winners)} configurations")


if __name__ == "__main__":
    main()
