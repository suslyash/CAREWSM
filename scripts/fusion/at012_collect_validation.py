"""Collect AT012 validation metrics, residuals and Text permutation diagnostics."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import chimera_plugin
from chimera_ml.core.config import ExperimentConfig
from chimera_ml.training.builders import BuildContext, build_datamodule, build_model
from fusion.data.carewsm_trimodal_dataset import trimodal_collate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/at012_control"
TASKS = ("depression", "parkinson")


def metrics(pred, target, mask):
    result = {}
    for index, task in enumerate(TASKS):
        valid = mask[:, index]
        y = target[valid, index].astype(int)
        p = pred[valid, index].astype(int)
        recalls = [
            float((p[y == label] == label).mean())
            for label in (0, 1)
            if np.any(y == label)
        ]
        f1 = []
        supports = []
        for label in (0, 1):
            tp = int(((p == label) & (y == label)).sum())
            fp = int(((p == label) & (y != label)).sum())
            fn = int(((p != label) & (y == label)).sum())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1.append(
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            supports.append(int((y == label).sum()))
        result[task] = {
            "macro_f1": float(np.mean(f1)),
            "weighted_f1": float(np.average(f1, weights=supports)),
            "macro_recall": float(np.mean(recalls)),
            "weighted_recall": float(np.average(recalls, weights=supports)),
            "patient_recall": recalls[-1] if len(recalls) == 2 else None,
            "healthy_recall": recalls[0] if recalls else None,
            "observed": int(valid.sum()),
        }
    result["overall_uar"] = float(np.mean([result[t]["macro_recall"] for t in TASKS]))
    return result


def run_model(model, samples):
    loader = DataLoader(
        samples,
        batch_size=64,
        shuffle=False,
        num_workers=0,
        collate_fn=trimodal_collate,
    )
    outputs = {
        "pred": [],
        "base": [],
        "delta": [],
        "gate": [],
        "target": [],
        "mask": [],
    }
    for batch in loader:
        with torch.no_grad():
            output = model(batch)
        outputs["pred"].append(output.preds.numpy())
        outputs["base"].append(output.aux["base_logits"].numpy())
        outputs["delta"].append(output.aux["delta"].numpy())
        outputs["gate"].append(output.aux["gate"].numpy())
        outputs["target"].append(batch.targets.numpy())
        outputs["mask"].append(batch.masks["observed_targets"].numpy())
    return {key: np.concatenate(value) for key, value in outputs.items()}


def main():
    chimera_plugin.register()
    rows = []
    summaries = []
    permutations = []
    for variant in ("AT1", "AT2"):
        for fold in range(5):
            config_path = (
                ROOT
                / f"configs/fusion/at012_control/{variant.lower()}__fold{fold}.yaml"
            )
            config = ExperimentConfig.from_yaml(str(config_path))
            context = BuildContext(config=config, stage="eval")
            config.section("data")["params"]["extra_logit_modalities"] = [
                "audio",
                "text",
            ]
            data = build_datamodule(config.section("data"), context=context)
            run_dirs = sorted(
                (ROOT / "logs/fusion/at012_control").glob(
                    f"{variant.lower()}__fold{fold}_*/checkpoints"
                )
            )
            checkpoint = sorted(run_dirs[0].glob("epoch=*.pt"))[0]
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = build_model(config.section("model"), context=context)
            model.load_state_dict(state["model_state_dict"])
            model.eval()
            for view in ("val_care", "val_wsm"):
                samples = [
                    data.val_dataset[view][i]
                    for i in range(len(data.val_dataset[view]))
                ]
                intact = run_model(model, samples)
                intact_metrics = metrics(
                    intact["pred"] >= 0, intact["target"], intact["mask"]
                )
                for task_index, task in enumerate(TASKS):
                    valid = intact["mask"][:, task_index]
                    changed = (intact["pred"][:, task_index] >= 0) != (
                        intact["base"][:, task_index] >= 0
                    )
                    corrected = (
                        (
                            (intact["base"][:, task_index] >= 0)
                            != (intact["target"][:, task_index] >= 0)
                        )
                        & (
                            (intact["pred"][:, task_index] >= 0)
                            == (intact["target"][:, task_index] >= 0)
                        )
                        & valid
                    )
                    damaged = (
                        (
                            (intact["base"][:, task_index] >= 0)
                            == (intact["target"][:, task_index] >= 0)
                        )
                        & (
                            (intact["pred"][:, task_index] >= 0)
                            != (intact["target"][:, task_index] >= 0)
                        )
                        & valid
                    )
                    rows.append(
                        {
                            "configuration": variant,
                            "fold": fold,
                            "corpus": view.removeprefix("val_"),
                            "task": task,
                            "macro_f1": intact_metrics[task]["macro_f1"],
                            "weighted_f1": intact_metrics[task]["weighted_f1"],
                            "macro_recall": intact_metrics[task]["macro_recall"],
                            "weighted_recall": intact_metrics[task]["weighted_recall"],
                            "patient_recall": intact_metrics[task]["patient_recall"],
                            "healthy_recall": intact_metrics[task]["healthy_recall"],
                            "observed": intact_metrics[task]["observed"],
                            "audio_errors_corrected": int(corrected.sum()),
                            "correct_audio_damaged": int(damaged.sum()),
                            "changed_fraction": float(changed[valid].mean()),
                            "mean_abs_delta": float(
                                np.abs(intact["delta"][valid, task_index]).mean()
                            ),
                            "gate_mean": float(
                                intact["gate"][valid, task_index].mean()
                            ),
                            "gate_sd": float(intact["gate"][valid, task_index].std()),
                        }
                    )
                for seed in range(100, 110):
                    rng = np.random.default_rng(seed)
                    order = rng.permutation(len(samples))
                    permuted = []
                    for index, source_index in enumerate(order):
                        sample = dict(samples[index])
                        sample["inputs"] = dict(sample["inputs"])
                        sample["inputs"]["text"] = samples[source_index]["inputs"][
                            "text"
                        ]
                        sample["inputs"]["text_logits"] = samples[source_index][
                            "inputs"
                        ]["text_logits"]
                        permuted.append(sample)
                    result = run_model(model, permuted)
                    changed_pred = (result["pred"] >= 0) != (intact["pred"] >= 0)
                    permutations.append(
                        {
                            "configuration": variant,
                            "fold": fold,
                            "corpus": view.removeprefix("val_"),
                            "seed": seed,
                            "intact_overall_uar": intact_metrics["overall_uar"],
                            "permuted_overall_uar": metrics(
                                result["pred"] >= 0, result["target"], result["mask"]
                            )["overall_uar"],
                            "uar_change": metrics(
                                result["pred"] >= 0, result["target"], result["mask"]
                            )["overall_uar"]
                            - intact_metrics["overall_uar"],
                            "mean_abs_logit_difference": float(
                                np.abs(result["pred"] - intact["pred"]).mean()
                            ),
                            "changed_binary_predictions": int(changed_pred.sum()),
                        }
                    )
    with (OUT / "validation_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (OUT / "validation_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "configuration",
                "overall_val_uar_mean",
                "overall_val_uar_sd",
                "folds",
            ),
        )
        writer.writeheader()
        for variant in ("AT1", "AT2"):
            values = [
                np.mean(
                    [
                        r["macro_recall"]
                        for r in rows
                        if r["configuration"] == variant and r["fold"] == fold
                    ]
                )
                for fold in range(5)
            ]
            writer.writerow(
                {
                    "configuration": variant,
                    "overall_val_uar_mean": float(np.mean(values)),
                    "overall_val_uar_sd": float(np.std(values, ddof=1)),
                    "folds": 5,
                }
            )
    (OUT / "text_contribution.json").write_text(
        json.dumps(permutations, indent=2) + "\n"
    )
    residuals = {
        variant: {"parameter_count": sum(p.numel() for p in model.parameters())}
        for variant in ("AT1", "AT2")
    }
    (OUT / "residual_analysis.json").write_text(
        json.dumps({"rows": rows, "architecture": residuals}, indent=2) + "\n"
    )
    winners = []
    for variant in ("AT1", "AT2"):
        values = [
            np.mean(
                [
                    r["macro_recall"]
                    for r in rows
                    if r["configuration"] == variant and r["fold"] == fold
                ]
            )
            for fold in range(5)
        ]
        checkpoints = sorted(
            (ROOT / "logs/fusion/at012_control").glob(
                f"{variant.lower()}__fold*_*/checkpoints/epoch=*.pt"
            )
        )
        winners.append(
            {
                "configuration": variant,
                "overall_val_uar_mean": float(np.mean(values)),
                "overall_val_uar_sd": float(np.std(values, ddof=1)),
                "checkpoint_sha256": [
                    hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in checkpoints
                ],
            }
        )
    winner = max(
        winners,
        key=lambda item: (item["overall_val_uar_mean"], item["configuration"] == "AT1"),
    )
    (OUT / "selected_winners.json").write_text(
        json.dumps(
            {
                "candidates": winners,
                "selected": winner,
                "test_evaluation": "NOT RUN; manager decision required",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
