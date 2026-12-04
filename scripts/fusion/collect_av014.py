"""Freeze AV-014 validation winners and evaluate frozen TEST checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import torch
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

import chimera_plugin

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/fusion/av014"
RUNTIME = ROOT / "logs/fusion/av014"
REPORT = ROOT / "reports/av014"
COMPONENTS = ("care/depression", "care/parkinson", "wsm/depression", "wsm/parkinson")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_for(run: str) -> Path:
    candidates = sorted(
        (path for path in RUNTIME.glob(f"{run}_*") if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(run)
    return candidates[-1]


def checkpoint(runtime: Path) -> Path:
    files = sorted(
        runtime.glob("checkpoints/epoch=*_val_mean_corpora_tasks_macro_recall=*.pt")
    )
    if len(files) != 1:
        raise RuntimeError(
            f"{runtime}: expected one selected checkpoint, found {len(files)}"
        )
    return files[0]


def evaluate(config_path: Path, checkpoint_path: Path, split: str) -> dict[str, float]:
    chimera_plugin.register()
    config = ExperimentConfig.from_yaml(str(config_path))
    define_seed(int(config.get("seed")))
    context = BuildContext(config=config, stage="eval")
    config.section("data").get("params")["num_workers"] = 0
    data = build_datamodule(config.section("data"), context=context)
    model = build_model(config.section("model"), context=context)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    trainer = Trainer(
        model=model,
        loss_fn=build_loss(config.section("loss"), context=context),
        optimizer=None,
        metrics=build_metrics(config.get("metrics"), context=context),
        config=build_train_config(config.section("train")),
        callbacks=[],
    )
    loaders = data.val_dataloader() if split == "val" else data.test_dataloader()
    return {key: float(value) for key, value in trainer.evaluate(loaders).items()}


def rows() -> list[dict[str, str]]:
    with (CONFIGS / "manifest.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def collect_validation() -> None:
    results = []
    for row in rows():
        config = ROOT / row["config"]
        runtime = runtime_for(f"{row['configuration'].lower()}__fold{row['fold']}")
        selected = checkpoint(runtime)
        metrics = evaluate(config, selected, "val")
        overall = statistics.mean(
            metrics[f"val_{component}/macro_recall"] for component in COMPONENTS
        )
        results.append(
            {
                **row,
                "checkpoint": str(selected),
                "checkpoint_sha256": sha256(selected),
                "config_sha256": sha256(config),
                "overall_val_uar": overall,
                "metrics": metrics,
            }
        )
        print(row["configuration"], row["fold"], f"VAL={overall:.6f}", flush=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "validation_results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    candidates = []
    for configuration in ("F4", "F5", "F7"):
        group = [row for row in results if row["configuration"] == configuration]
        values = [row["overall_val_uar"] for row in group]
        candidates.append(
            {
                "configuration": configuration,
                "mean": statistics.mean(values),
                "sd": statistics.stdev(values),
                "folds": group,
            }
        )
    winner = max(
        candidates,
        key=lambda row: (row["mean"], -["F4", "F5", "F7"].index(row["configuration"])),
    )
    manifest = {
        "selection": "validation_only",
        "winner": winner,
        "candidates": candidates,
    }
    (REPORT / "selected_winners.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("winner", winner["configuration"], winner["mean"])


def final_test() -> None:
    manifest = json.loads((REPORT / "selected_winners.json").read_text())
    winner = manifest["winner"]
    validation = json.loads((REPORT / "validation_results.json").read_text())
    results = {}
    for configuration in [winner["configuration"], "F1", "F3", "F5"]:
        output = []
        for row in validation:
            if row["configuration"] != configuration:
                continue
            config = ROOT / row["config"]
            selected = Path(row["checkpoint"])
            if (
                sha256(config) != row["config_sha256"]
                or sha256(selected) != row["checkpoint_sha256"]
            ):
                raise RuntimeError("frozen AV-014 selection hash mismatch")
            output.append(
                {"fold": row["fold"], "metrics": evaluate(config, selected, "test")}
            )
            print(configuration, row["fold"], "TEST", flush=True)
        results[configuration] = output
    (REPORT / "final_test.json").write_text(
        json.dumps({"winner": winner["configuration"], "controls": results}, indent=2)
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("validate", "final-test"))
    args = parser.parse_args()
    if args.action == "validate":
        collect_validation()
    else:
        final_test()


if __name__ == "__main__":
    main()
