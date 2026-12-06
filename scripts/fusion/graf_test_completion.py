"""Evaluate the fixed AT1 and VT1 Validation checkpoints on TEST."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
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
RUNTIME_ROOT = Path("/media/maxim/Programs/Projects/CAREWSM")
REPORT = ROOT / "reports/graf_test_completion"
METRICS = (
    "macro_f1",
    "weighted_f1",
    "macro_recall",
    "weighted_recall",
    "patient_recall",
    "healthy_recall",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_rows() -> list[dict[str, Any]]:
    at = json.loads((ROOT / "reports/at012_control/selected_winners.json").read_text())
    at_selected = at["selected"]
    vt_fold_rows = list(
        csv.DictReader((ROOT / "reports/vt012/validation_fold_results.csv").open())
    )
    rows = []
    for fold, (checkpoint, checkpoint_sha, config_sha) in enumerate(
        zip(
            at_selected["checkpoint_paths"],
            at_selected["checkpoint_sha256"],
            at_selected["config_sha256"],
            strict=True,
        )
    ):
        config = ROOT / f"configs/fusion/at012_control/at1__fold{fold}.yaml"
        path = RUNTIME_ROOT / checkpoint
        rows.append(
            {
                "id": 6,
                "configuration": "AT1",
                "publication_name": "Audio Logits + GRAF (A2T9)",
                "fold": fold,
                "config": str(config.relative_to(ROOT)),
                "config_sha256": sha256(config),
                "expected_config_sha256": config_sha,
                "checkpoint": checkpoint,
                "checkpoint_sha256": sha256(path),
                "expected_checkpoint_sha256": checkpoint_sha,
                "selected_epoch": int(path.name.split("=", 1)[1].split("_", 1)[0]),
                "selected_val_overall_uar": at_selected["overall_val_uar_mean"],
                "architecture": "FeatureAnchoredM2; audio_id2 + text_id9; audio-logit anchor",
            }
        )
    for row in vt_fold_rows:
        if row["configuration"] != "VT1":
            continue
        config = ROOT / f"configs/fusion/vt012/vt1__fold{row['fold']}.yaml"
        path = RUNTIME_ROOT / row["best_checkpoint"]
        rows.append(
            {
                "id": 7,
                "configuration": "VT1",
                "publication_name": "Video Logits + GRAF (V4T9)",
                "fold": int(row["fold"]),
                "config": str(config.relative_to(ROOT)),
                "config_sha256": sha256(config),
                "expected_config_sha256": sha256(config),
                "checkpoint": row["best_checkpoint"],
                "checkpoint_sha256": sha256(path),
                "expected_checkpoint_sha256": row["best_checkpoint_sha256"],
                "selected_epoch": int(row["best_epoch"]),
                "selected_val_overall_uar": float(row["primary_val_overall_uar"]),
                "architecture": "VT012FeatureAnchoredM2; video_4 + text_id9; video-logit anchor",
            }
        )
    if len(rows) != 10:
        raise RuntimeError(f"expected 10 selected checkpoints, found {len(rows)}")
    for row in rows:
        if row["checkpoint_sha256"] != row["expected_checkpoint_sha256"]:
            raise RuntimeError(f"checkpoint SHA mismatch: {row['checkpoint']}")
        if row["config_sha256"] != row["expected_config_sha256"]:
            raise RuntimeError(f"config SHA mismatch: {row['config']}")
    return rows


def evaluate(row: dict[str, Any]) -> dict[str, Any]:
    config_path = ROOT / row["config"]
    checkpoint_path = RUNTIME_ROOT / row["checkpoint"]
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
    model_state = state["model_state_dict"]
    if "queries" in model_state and "queries.0" in trainer.model.state_dict():
        # Historical VT/AT checkpoints predate the task-private ParameterList
        # naming used by the current model registration. Do not modify the file.
        queries = model_state.pop("queries")
        model_state["queries.0"] = queries[0]
        model_state["queries.1"] = queries[1]
    trainer.model.load_state_dict(model_state, strict=True)
    loaders = data.test_dataloader()
    loaders = {key: loaders[key] for key in ("test_care", "test_wsm")}
    counts = {key: len(loader.dataset) for key, loader in loaders.items()}
    result = trainer.evaluate(loaders)
    output = dict(row)
    output.update(
        {
            "test_care_samples": counts["test_care"],
            "test_wsm_samples": counts["test_wsm"],
            "provenance": "post-training inference on fixed TEST loaders",
        }
    )
    for corpus in ("care", "wsm"):
        for task in ("depression", "parkinson"):
            for metric in METRICS:
                output[f"test_{corpus}_{task}_{metric}"] = result[
                    f"test_{corpus}/{task}/{metric}"
                ]
    return output


def mean_sd(rows: list[dict[str, Any]], key: str) -> str:
    values = [float(row[key]) * 100.0 for row in rows]
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


def write_outputs(rows: list[dict[str, Any]]) -> None:
    by_config = {config: [row for row in rows if row["configuration"] == config] for config in ("AT1", "VT1")}
    fold_fields = list(rows[0])
    with (REPORT / "test_results_by_fold.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fold_fields)
        writer.writeheader()
        writer.writerows(rows)
    aggregate = []
    publication = []
    tex = []
    names = {"AT1": (6, "Audio Logits +\\\\GRAF (A2T9)"), "VT1": (7, "Video Logits +\\\\GRAF (V4T9)")}
    for config in ("AT1", "VT1"):
        group = by_config[config]
        aggregate_row = {"id": names[config][0], "configuration": config, "folds": 5}
        for corpus in ("care", "wsm"):
            for task in ("depression", "parkinson"):
                for metric in METRICS:
                    aggregate_row[f"{corpus}_{task}_{metric}"] = mean_sd(group, f"test_{corpus}_{task}_{metric}")
        for task in ("depression", "parkinson"):
            for metric in METRICS:
                values = [
                    (float(row[f"test_care_{task}_{metric}"]) + float(row[f"test_wsm_{task}_{metric}"])) / 2
                    for row in group
                ]
                aggregate_row[f"care_wsm_{task}_{metric}"] = f"{statistics.mean(values)*100:.2f} ± {statistics.stdev(values)*100:.2f}"
        aggregate_row["overall_uar"] = mean_sd(
            [
                {"value": sum(float(row[f"test_{corpus}_{task}_macro_recall"]) for corpus in ("care", "wsm") for task in ("depression", "parkinson")) / 4}
                for row in group
            ],
            "value",
        )
        aggregate.append(aggregate_row)
        for row_index, (task, label) in enumerate((("depression", "Depression"), ("parkinson", "PD"), ("average", "Average"))):
            values = {}
            for corpus in ("care", "wsm"):
                for metric in ("macro_recall", "patient_recall", "healthy_recall"):
                    if task == "average":
                        key = f"test_{corpus}_{{task}}_{metric}"
                        vals = [(float(row[key.format(task="depression")]) + float(row[key.format(task="parkinson")])) / 2 for row in group]
                    else:
                        vals = [float(row[f"test_{corpus}_{task}_{metric}"]) for row in group]
                    values[f"{corpus}_{metric}"] = f"{statistics.mean(vals)*100:.2f} ± {statistics.stdev(vals)*100:.2f}"
            for metric in ("macro_recall", "patient_recall", "healthy_recall"):
                if task == "average":
                    vals = [
                        sum(float(row[f"test_{corpus}_{component}_{metric}"]) for corpus in ("care", "wsm") for component in ("depression", "parkinson")) / 4
                        for row in group
                    ]
                else:
                    vals = [(float(row[f"test_care_{task}_{metric}"]) + float(row[f"test_wsm_{task}_{metric}"])) / 2 for row in group]
                values[f"care_wsm_{metric}"] = f"{statistics.mean(vals)*100:.2f} ± {statistics.stdev(vals)*100:.2f}"
            publication.append({"ID": names[config][0], "Configuration": names[config][1].replace("\\\\", " "), "Task": label, **values})
            prefix = (
                f"\\multirow{{3}}{{*}}{{{names[config][0]}}} & "
                f"\\multirow{{3}}{{3.60cm}}{{\\raggedright\\shortstack[l]{{{names[config][1]}}}}} & "
                if row_index == 0
                else "& & "
            )
            tex.append(prefix + f"{label} & " + " & ".join(f"${values[key]}$" for key in ("care_macro_recall", "care_patient_recall", "care_healthy_recall", "wsm_macro_recall", "wsm_patient_recall", "wsm_healthy_recall", "care_wsm_macro_recall", "care_wsm_patient_recall", "care_wsm_healthy_recall")) + r" \\ ")
        tex.append(r"\hline")
    with (REPORT / "test_aggregate_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)
    with (REPORT / "publication_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(publication[0]))
        writer.writeheader()
        writer.writerows(publication)
    (REPORT / "publication_rows.tex").write_text("\n".join(tex) + "\n")
    (REPORT / "verification.json").write_text(json.dumps({"fold_records": len(rows), "configs": ["AT1", "VT1"], "test_care_counts": sorted({row["test_care_samples"] for row in rows}), "test_wsm_counts": sorted({row["test_wsm_samples"] for row in rows}), "checkpoint_kind": "best_trained", "selection_source": "historical Validation only", "mtl001_interrupted": False}, indent=2) + "\n")
    (REPORT / "FINAL_REPORT.md").write_text("# GRAF TEST Completion\n\nExactly 10 fixed Validation-selected checkpoints were evaluated on the fixed CARE and WSM TEST loaders: AT1 (A2T9) and VT1 (V4T9), five folds each. No training, checkpoint modification, Epoch-0 evaluation, or alternative configuration evaluation was performed.\n\nTEST is descriptive exploratory evidence; upstream supervised feature provenance remains UNKNOWN/BLOCKED and the fixed TEST sets have been reused across campaigns.\n\nSee `publication_rows.tex` for the six publication rows and `test_aggregate_results.csv` for full aggregate metrics.\n")


def main() -> None:
    chimera_plugin.register()
    REPORT.mkdir(parents=True, exist_ok=True)
    selected = selected_rows()
    (REPORT / "test_selection.json").write_text(json.dumps({"test_authorized": True, "selected_checkpoints": selected}, indent=2) + "\n")
    rows = [evaluate(row) for row in selected]
    write_outputs(rows)
    print(f"evaluated={len(rows)}")


if __name__ == "__main__":
    main()
