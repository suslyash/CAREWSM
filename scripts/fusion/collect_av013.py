"""Select AV-013 from validation and run frozen winner diagnostics/TEST."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import torch
import yaml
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

import chimera_plugin
from av012_study import evaluate
from collect_results import checkpoint

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/fusion/av013"
RUNTIME = ROOT / "logs/fusion/av013"
REPORT = ROOT / "reports/av013"
COMPONENTS = ("care/depression", "care/parkinson", "wsm/depression", "wsm/parkinson")
METRICS = (
    "macro_f1",
    "weighted_f1",
    "macro_recall",
    "weighted_recall",
    "patient_recall",
    "healthy_recall",
)
ORDER = {"h1__l1": 0, "h1__l2": 1, "h2__l1": 2, "h2__l2": 3, "h3__l1": 4, "h3__l2": 5}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows() -> list[dict]:
    output = []
    for model in ("h1", "h2", "h3"):
        for loss in ("l1", "l2"):
            fold_rows = []
            for fold in range(5):
                name = f"avt__{model}__{loss}__fold{fold}"
                runtimes = sorted(p for p in RUNTIME.glob(name + "_*") if p.is_dir())
                if len(runtimes) != 1:
                    raise RuntimeError(
                        f"{name}: expected one runtime, found {runtimes}"
                    )
                selected, epoch, monitor, error = checkpoint(runtimes[0])
                if error or selected is None:
                    raise RuntimeError(f"{name}: {error}")
                summary = runtimes[0] / "summary.txt"
                with summary.open(newline="") as handle:
                    values = list(csv.DictReader(handle, delimiter=";"))
                row = next(item for item in values if item["epoch"] == str(epoch))
                metrics = {
                    f"val_{component}/{metric}": float(
                        row[f"val_{component.replace('/', '_')}_{metric}"]
                    )
                    for component in COMPONENTS
                    for metric in METRICS
                }
                components = [
                    metrics[f"val_{component}/macro_recall"] for component in COMPONENTS
                ]
                fold_rows.append(
                    {
                        "fold": fold,
                        "runtime": str(runtimes[0]),
                        "checkpoint": str(selected),
                        "checkpoint_sha256": sha256(selected),
                        "selected_epoch": epoch,
                        "selected_val_monitor": monitor,
                        "val": metrics,
                        "overall_val_uar": statistics.mean(components),
                    }
                )
            values = [item["overall_val_uar"] for item in fold_rows]
            output.append(
                {
                    "model": model,
                    "loss": loss,
                    "key": f"{model}__{loss}",
                    "folds": fold_rows,
                    "overall_val_uar_mean": statistics.mean(values),
                    "overall_val_uar_sd": statistics.stdev(values),
                }
            )
    return output


def select() -> dict:
    candidates = rows()
    winner = max(
        candidates, key=lambda item: (item["overall_val_uar_mean"], -ORDER[item["key"]])
    )
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "selected_winners.json").write_text(
        json.dumps(
            {
                "selection": "validation_only",
                "winner": winner,
                "candidates": [
                    {
                        k: item[k]
                        for k in (
                            "model",
                            "loss",
                            "overall_val_uar_mean",
                            "overall_val_uar_sd",
                        )
                    }
                    for item in candidates
                ],
            },
            indent=2,
        )
        + "\n"
    )
    return winner


def test_winner(winner: dict) -> dict:
    for fold in winner["folds"]:
        config = (
            CONFIGS
            / f"avt__{winner['model']}__{winner['loss']}__fold{fold['fold']}.yaml"
        )
        fold["test"] = evaluate(config, Path(fold["checkpoint"]), "test")
        fold["overall_test_uar"] = statistics.mean(
            fold["test"][f"test_{component}/macro_recall"] for component in COMPONENTS
        )
    summary = {}
    for split in ("val", "test"):
        summary[f"{split}_overall_uar_mean"] = statistics.mean(
            fold[f"overall_{split}_uar"] for fold in winner["folds"]
        )
        summary[f"{split}_overall_uar_sd"] = statistics.stdev(
            fold[f"overall_{split}_uar"] for fold in winner["folds"]
        )
        for component in COMPONENTS:
            for metric in METRICS:
                values = [
                    fold[split][f"{split}_{component}/{metric}"]
                    for fold in winner["folds"]
                ]
                summary[f"{split}_{component}/{metric}_mean"] = statistics.mean(values)
                summary[f"{split}_{component}/{metric}_sd"] = statistics.stdev(values)
    payload = {"winner": winner, "summary": summary}
    (REPORT / "final_test.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("validate", "final-test"))
    args = parser.parse_args()
    chimera_plugin.register()
    winner = select()
    if args.action == "final-test":
        test_winner(winner)
    print(
        json.dumps(
            {
                k: winner[k]
                for k in ("model", "loss", "overall_val_uar_mean", "overall_val_uar_sd")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
