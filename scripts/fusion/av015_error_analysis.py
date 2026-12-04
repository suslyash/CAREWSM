"""Descriptive Audio-error feasibility analysis using stored multimodal logits."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import chimera_plugin
from chimera_ml.core.config import ExperimentConfig
from chimera_ml.training.builders import BuildContext, build_datamodule
from fusion.data.carewsm_trimodal_dataset import trimodal_collate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/av015"
TASKS = ("depression", "parkinson")
INTERVALS = ((0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 4), (4, float("inf")))
BOUNDS = (0.75, 1.0, 1.25, 2.0, 3.0, 4.0)


def uar(pred: np.ndarray, target: np.ndarray) -> float:
    recalls = []
    for label in (0, 1):
        mask = target == label
        if mask.any():
            recalls.append(float((pred[mask] == target[mask]).mean()))
    return float(np.mean(recalls)) if recalls else float("nan")


def summarize_rows(rows: list[dict]) -> dict:
    out = {"rows": len(rows), "tasks": {}}
    for task in TASKS:
        subset = [row for row in rows if row["task"] == task]
        out["tasks"][task] = {
            "observed_targets": len(subset),
            "audio_errors": sum(row["audio_error"] for row in subset),
            "audio_error_prevalence": (
                float(np.mean([row["audio_error"] for row in subset]))
                if subset
                else None
            ),
        }
    return out


def collect(fold: int, split: str) -> list[dict]:
    config = ExperimentConfig.from_yaml(
        str(ROOT / f"configs/fusion/at012_control/at1__fold{fold}.yaml")
    )
    context = BuildContext(config=config, stage="eval")
    section = config.section("data")
    section["params"]["modalities"] = ["audio", "video", "text"]
    section["params"]["extra_logit_modalities"] = ["audio", "video", "text"]
    data = build_datamodule(section, context=context)
    datasets = data.train_dataset if split == "train" else data.val_dataset
    rows = []
    for view in ("train",) if split == "train" else ("val_care", "val_wsm"):
        dataset = datasets if split == "train" else datasets[view]
        loader = DataLoader(
            dataset,
            batch_size=64,
            shuffle=False,
            num_workers=0,
            collate_fn=trimodal_collate,
        )
        corpus = "joint" if split == "train" else view.removeprefix("val_")
        for batch in loader:
            targets = batch.targets.numpy()
            observed = batch.masks["observed_targets"].numpy()
            logits = {
                name: batch.inputs[f"{name}_logits"][:, 0].numpy()
                for name in ("audio", "video", "text")
            }
            for index in range(len(targets)):
                for task_index, task in enumerate(TASKS):
                    if not observed[index, task_index]:
                        continue
                    audio_logit = float(logits["audio"][index, task_index])
                    target = int(targets[index, task_index])
                    predictions = {
                        name: int(values[index, task_index] >= 0)
                        for name, values in logits.items()
                    }
                    audio_prediction = predictions["audio"]
                    rows.append(
                        {
                            "fold": fold,
                            "split": split,
                            "corpus": corpus,
                            "task": task,
                            "target": target,
                            "audio_logit": audio_logit,
                            "audio_prediction": audio_prediction,
                            "audio_error": int(audio_prediction != target),
                            "audio_abs": abs(audio_logit),
                            "video_prediction": predictions["video"],
                            "text_prediction": predictions["text"],
                        }
                    )
    return rows


def rule_metrics(rows: list[dict]) -> dict:
    rules = {
        "video_disagrees": lambda r: r["video_prediction"] != r["audio_prediction"],
        "text_disagrees": lambda r: r["text_prediction"] != r["audio_prediction"],
        "both_disagree": lambda r: r["video_prediction"] != r["audio_prediction"]
        and r["text_prediction"] != r["audio_prediction"],
        "either_disagrees": lambda r: r["video_prediction"] != r["audio_prediction"]
        or r["text_prediction"] != r["audio_prediction"],
        "audio_abs_below_1": lambda r: r["audio_abs"] < 1.0,
        "audio_abs_below_2": lambda r: r["audio_abs"] < 2.0,
        "audio_abs_below_2_and_disagrees": lambda r: r["audio_abs"] < 2.0
        and (
            r["video_prediction"] != r["audio_prediction"]
            or r["text_prediction"] != r["audio_prediction"]
        ),
    }
    result = {}
    for name, rule in rules.items():
        selected = [rule(row) for row in rows]
        errors = [bool(row["audio_error"]) for row in rows]
        tp = sum(a and b for a, b in zip(selected, errors))
        predicted = [
            row["audio_prediction"] ^ int(flag) for row, flag in zip(rows, selected)
        ]
        result[name] = {
            "precision": tp / sum(selected) if sum(selected) else None,
            "recall": tp / sum(errors) if sum(errors) else None,
            "coverage": float(np.mean(selected)) if selected else None,
            "flipped_uar": (
                uar(np.asarray(predicted), np.asarray([row["target"] for row in rows]))
                if rows
                else None
            ),
        }
    return result


def main() -> None:
    chimera_plugin.register()
    all_rows = []
    feasibility = {}
    learnability = {}
    for fold in range(5):
        for split in ("train", "val"):
            rows = collect(fold, split)
            all_rows.extend(rows)
            groups = (
                [("joint", rows)]
                if split == "train"
                else [
                    (corpus, [r for r in rows if r["corpus"] == corpus])
                    for corpus in ("care", "wsm")
                ]
            )
            for corpus, corpus_rows in groups:
                key = f"{split}/{corpus}/fold{fold}"
                feasibility[key] = {}
                learnability[key] = {}
                for task in TASKS:
                    subset = [r for r in corpus_rows if r["task"] == task]
                    errors = [r for r in subset if r["audio_error"]]
                    correct = [r for r in subset if not r["audio_error"]]
                    intervals = []
                    for low, high in INTERVALS:
                        bucket = [r for r in errors if low <= r["audio_abs"] < high]
                        intervals.append(
                            {
                                "low": low,
                                "high": high,
                                "errors": len(bucket),
                                "patient_errors": sum(r["target"] == 1 for r in bucket),
                                "healthy_errors": sum(r["target"] == 0 for r in bucket),
                            }
                        )
                    feasibility[key][task] = {
                        "audio_errors_by_abs_logit": intervals,
                        "bounds": {
                            str(bound): {
                                "correctable_errors": sum(
                                    r["audio_abs"] <= bound for r in errors
                                ),
                                "correctable_fraction_of_errors": (
                                    sum(r["audio_abs"] <= bound for r in errors)
                                    / len(errors)
                                    if errors
                                    else None
                                ),
                                "ideal_uar": uar(
                                    np.asarray(
                                        [
                                            (
                                                r["target"]
                                                if r["audio_abs"] <= bound
                                                and r["audio_error"]
                                                else r["audio_prediction"]
                                            )
                                            for r in subset
                                        ]
                                    ),
                                    np.asarray([r["target"] for r in subset]),
                                ),
                            }
                            for bound in BOUNDS
                        },
                        "audio_uar": uar(
                            np.asarray([r["audio_prediction"] for r in subset]),
                            np.asarray([r["target"] for r in subset]),
                        ),
                    }
                    learnability[key][task] = {
                        "observed_targets": len(subset),
                        "audio_errors": len(errors),
                        "audio_error_prevalence": (
                            len(errors) / len(subset) if subset else None
                        ),
                        "error_patient_prevalence": (
                            sum(r["target"] == 1 for r in errors)
                            / sum(r["target"] == 1 for r in subset)
                            if any(r["target"] == 1 for r in subset)
                            else None
                        ),
                        "error_healthy_prevalence": (
                            sum(r["target"] == 0 for r in errors)
                            / sum(r["target"] == 0 for r in subset)
                            if any(r["target"] == 0 for r in subset)
                            else None
                        ),
                        "errors_text_correct": sum(
                            r["text_prediction"] == r["target"] for r in errors
                        ),
                        "errors_video_correct": sum(
                            r["video_prediction"] == r["target"] for r in errors
                        ),
                        "errors_either_correct": sum(
                            r["text_prediction"] == r["target"]
                            or r["video_prediction"] == r["target"]
                            for r in errors
                        ),
                        "errors_both_correct": sum(
                            r["text_prediction"] == r["target"]
                            and r["video_prediction"] == r["target"]
                            for r in errors
                        ),
                        "errors_all_modalities_wrong": sum(
                            r["text_prediction"] != r["target"]
                            and r["video_prediction"] != r["target"]
                            for r in errors
                        ),
                        "correct_audio_agreement": {
                            "text": sum(
                                r["text_prediction"] == r["audio_prediction"]
                                for r in correct
                            ),
                            "video": sum(
                                r["video_prediction"] == r["audio_prediction"]
                                for r in correct
                            ),
                            "both": sum(
                                r["text_prediction"] == r["audio_prediction"]
                                and r["video_prediction"] == r["audio_prediction"]
                                for r in correct
                            ),
                        },
                        "rules": rule_metrics(subset),
                    }
    (OUT / "correction_feasibility.json").write_text(
        json.dumps(feasibility, indent=2) + "\n"
    )
    (OUT / "audio_error_learnability.json").write_text(
        json.dumps(learnability, indent=2) + "\n"
    )

    epoch0 = {
        f"{r['configuration']}/fold{r['fold']}": r
        for r in json.loads((OUT / "epoch0_validation.json").read_text())
    }
    diagnostics = json.loads((OUT / "diagnostics.json").read_text())
    summary = []
    for config in ("G1", "G2", "G3", "G4"):
        selected = []
        fold_labels = []
        fallback = 0
        for fold in range(5):
            audio_values = []
            trained_values = []
            for view in ("val_care", "val_wsm"):
                for task_index, task in enumerate(TASKS):
                    audio = epoch0[f"{config}/fold{fold}"]["views"][view][task][
                        "audio_uar"
                    ]
                    trained = diagnostics[f"{config}/fold{fold}"][view]["permutations"][
                        "text"
                    ][0][task_index]["intact_uar"]
                    audio_values.append(audio)
                    trained_values.append(trained)
            audio_overall = float(np.mean(audio_values))
            trained_overall = float(np.mean(trained_values))
            use_epoch0 = audio_overall >= trained_overall
            fallback += int(use_epoch0)
            fold_labels.append("epoch0" if use_epoch0 else "trained")
            selected.append(max(audio_overall, trained_overall))
        summary.append(
            {
                "configuration": config,
                "overall_val_uar_mean": float(np.mean(selected)),
                "overall_val_uar_sd": float(np.std(selected, ddof=1)),
                "selected_folds": fold_labels,
                "fallback_count": fallback,
            }
        )
    with (OUT / "epoch0_adjusted_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "configuration",
                "overall_val_uar_mean",
                "overall_val_uar_sd",
                "fallback_count",
                "selected_folds",
            ),
        )
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
