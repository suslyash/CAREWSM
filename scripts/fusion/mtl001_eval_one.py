"""Evaluate one completed MTL001 run on fixed CARE/WSM TEST loaders."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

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
METRICS = (
    "macro_f1",
    "weighted_f1",
    "macro_recall",
    "weighted_recall",
    "patient_recall",
    "healthy_recall",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args()

    chimera_plugin.register()
    config = ExperimentConfig.from_yaml(str(args.config))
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
    checkpoint = sorted(
        args.run_directory.glob("checkpoints/epoch=*_val_mean_corpora_tasks_macro_recall=*.pt"),
        key=lambda path: path.stat().st_mtime,
    )[-1]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    trainer.model.load_state_dict(state["model_state_dict"], strict=True)
    result = trainer.evaluate(data.test_dataloader())
    row = {
        "configuration": args.config.stem,
        "config": str(args.config.relative_to(ROOT)),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "run_directory": str(args.run_directory.relative_to(ROOT)),
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_kind": "best_trained",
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
    (args.run_directory / "test_result.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
