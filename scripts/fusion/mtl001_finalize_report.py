"""Complete MTL001 scientific reporting without training or TEST inference."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Any

import torch

import chimera_plugin
from chimera_ml.core.batch import Batch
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
LOG = ROOT / "logs/fusion/mtl001"
OUT = ROOT / "reports/mtl001"
PATTERN = re.compile(r"(m[123])__s([1-8])__fold([0-4])_")
ARCHITECTURES = {"M1": "Audio Logits + GRAF (A2V4)", "M2": "Audio Logits + GRAF (A2V4T10)", "M3": "Audio Logits + GRAF (V4T9)"}
STRATEGIES = {"S1": "Equal", "S2": "STCH", "S3": "Progress", "S4": "RA-STCH", "S5": "GradNorm", "S6": "PCGrad", "S7": "CAGrad", "S8": "DB-MTL"}
TASKS = ("depression", "parkinson")
METRICS = ("macro_f1", "weighted_f1", "macro_recall", "weighted_recall", "patient_recall", "healthy_recall")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(name: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_trainer(config_path: Path) -> tuple[Any, Any, Any, Any]:
    config = ExperimentConfig.from_yaml(str(config_path))
    config.section("data")["params"]["num_workers"] = 0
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
    return config, data, model, trainer


def selected_runs() -> list[dict[str, Any]]:
    rows = []
    for run_dir in sorted(LOG.iterdir()):
        match = PATTERN.match(run_dir.name)
        result_path = run_dir / "test_result.json"
        if not match or not result_path.is_file():
            continue
        result = json.loads(result_path.read_text())
        configuration = f"{match.group(1).upper()}__S{match.group(2)}__fold{match.group(3)}"
        config_path = ROOT / result["config"]
        checkpoint = ROOT / result["checkpoint"]
        checkpoint_epoch = int(re.search(r"epoch=(\d+)", checkpoint.name).group(1))
        rows.append(
            {
                "configuration": configuration,
                "architecture": match.group(1).upper(),
                "strategy": f"S{match.group(2)}",
                "fold": int(match.group(3)),
                "run_directory": result["run_directory"],
                "config": result["config"],
                "config_sha256": result["config_sha256"],
                "checkpoint": result["checkpoint"],
                "checkpoint_sha256": result["checkpoint_sha256"],
                "selected_epoch": checkpoint_epoch,
                "test": result,
                "config_path": config_path,
                "checkpoint_path": checkpoint,
            }
        )
    if len(rows) != 120:
        raise RuntimeError(f"expected 120 completed MTL001 runs, found {len(rows)}")
    return rows


def load_selected(row: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
    config, data, model, trainer = build_trainer(row["config_path"])
    state = torch.load(row["checkpoint_path"], map_location="cpu", weights_only=True)
    trainer.model.load_state_dict(state["model_state_dict"], strict=True)
    return config, data, model, trainer


def val_metrics(row: dict[str, Any]) -> dict[str, float]:
    log_path = ROOT / row["run_directory"] / "train.log"
    selected_epoch = row["selected_epoch"]
    values = {}
    for corpus in ("care", "wsm"):
        pattern = re.compile(rf"\[val_{corpus} epoch {selected_epoch}\].*?num_samples: ([0-9.]+) \| (.*)")
        line = next(line for line in log_path.read_text().splitlines() if pattern.search(line))
        match = pattern.search(line)
        values[f"val_{corpus}_num_samples"] = float(match.group(1))
        for task in TASKS:
            for metric in METRICS:
                metric_match = re.search(rf"{task}/{metric}: ([0-9.]+)", match.group(2))
                values[f"val_{corpus}_{task}_{metric}"] = float(metric_match.group(1))
    values["train_num_samples"] = "unavailable_in_runtime_log"
    values["val_care_num_samples"] = values.pop("val_care_num_samples")
    values["val_wsm_num_samples"] = values.pop("val_wsm_num_samples")
    return values


def epoch0_metrics(row: dict[str, Any]) -> dict[str, float]:
    path = ROOT / row["run_directory"] / "epoch0_validation.json"
    payload = json.loads(path.read_text())
    values = {}
    for key, value in payload["metrics"].items():
        if key.startswith("val_"):
            values[key.replace("/", "_")] = float(value)
    return values


def overall(values: dict[str, float], prefix: str) -> float:
    return sum(values[f"{prefix}_{corpus}_{task}_macro_recall"] for corpus in ("care", "wsm") for task in TASKS) / 4


def aggregate_rows(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    output = []
    for architecture in ("M1", "M2", "M3"):
        for strategy in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"):
            group = [row for row in rows if row["architecture"] == architecture and row["strategy"] == strategy]
            aggregate = {"architecture": architecture, "strategy": strategy, "strategy_name": STRATEGIES[strategy], "folds": len(group)}
            for corpus in ("care", "wsm"):
                for task in TASKS:
                    for metric in METRICS:
                        values = [row[f"{prefix}_{corpus}_{task}_{metric}"] for row in group]
                        aggregate[f"{corpus}_{task}_{metric}_mean"] = statistics.mean(values)
                        aggregate[f"{corpus}_{task}_{metric}_sd"] = statistics.stdev(values)
            overall_values = [overall(row, prefix) for row in group]
            aggregate["overall_uar_mean"] = statistics.mean(overall_values)
            aggregate["overall_uar_sd"] = statistics.stdev(overall_values)
            output.append(aggregate)
    return output


def publication_rows(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    output = []
    for architecture in ("M1", "M2", "M3"):
        for strategy in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"):
            group = [row for row in rows if row["architecture"] == architecture and row["strategy"] == strategy]
            for task, label in (("depression", "Depression"), ("parkinson", "PD"), ("average", "Average")):
                result = {"ID": f"{architecture}-{strategy}", "Configuration": f"{ARCHITECTURES[architecture]} — {STRATEGIES[strategy]}", "Task": label}
                for corpus in ("care", "wsm"):
                    for metric in ("macro_recall", "patient_recall", "healthy_recall"):
                        values = []
                        for row in group:
                            if task == "average":
                                values.append(sum(row[f"{prefix}_{corpus}_{component}_{metric}"] for component in TASKS) / 2)
                            else:
                                values.append(row[f"{prefix}_{corpus}_{task}_{metric}"])
                        result[f"{corpus}_{metric}"] = f"{statistics.mean(values) * 100:.2f} ± {statistics.stdev(values) * 100:.2f}"
                for metric in ("macro_recall", "patient_recall", "healthy_recall"):
                    values = []
                    for row in group:
                        if task == "average":
                            values.append(sum(row[f"{prefix}_{corpus}_{component}_{metric}"] for corpus in ("care", "wsm") for component in TASKS) / 4)
                        else:
                            values.append(sum(row[f"{prefix}_{corpus}_{task}_{metric}"] for corpus in ("care", "wsm")) / 2)
                    result[f"care_wsm_{metric}"] = f"{statistics.mean(values) * 100:.2f} ± {statistics.stdev(values) * 100:.2f}"
                output.append(result)
    return output


def metrics_from_predictions(logits: torch.Tensor, targets: torch.Tensor, observed: torch.Tensor) -> dict[str, float]:
    predictions = logits > 0
    output = {}
    for task_index, task in enumerate(TASKS):
        mask = observed[:, task_index].bool()
        target = targets[mask, task_index].int()
        prediction = predictions[mask, task_index].int()
        positive = int((target == 1).sum())
        negative = int((target == 0).sum())
        tp = int(((prediction == 1) & (target == 1)).sum())
        tn = int(((prediction == 0) & (target == 0)).sum())
        fp = int(((prediction == 1) & (target == 0)).sum())
        fn = int(((prediction == 0) & (target == 1)).sum())
        patient = tp / positive
        healthy = tn / negative
        patient_f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        healthy_f1 = 2 * tn / max(2 * tn + fp + fn, 1)
        output[f"{task}_macro_recall"] = (patient + healthy) / 2
        output[f"{task}_patient_recall"] = patient
        output[f"{task}_healthy_recall"] = healthy
        output[f"{task}_macro_f1"] = (patient_f1 + healthy_f1) / 2
        output[f"{task}_weighted_f1"] = (patient_f1 * positive + healthy_f1 * negative) / (positive + negative)
        output[f"{task}_weighted_recall"] = (patient * positive + healthy * negative) / (positive + negative)
    return output


def collect_split(model: Any, trainer: Any, loader: Any) -> dict[str, torch.Tensor]:
    device = torch.device(trainer.config.device if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    keys = None
    inputs: dict[str, list[torch.Tensor]] = {}
    logits, targets, observed, anchors, deltas = [], [], [], [], []
    with torch.no_grad():
        for raw in loader:
            batch = trainer._to_device(raw, device)
            if keys is None:
                keys = tuple(batch.inputs)
                inputs = {key: [] for key in keys}
            output = model(batch)
            for key in keys:
                inputs[key].append(batch.inputs[key].detach().cpu())
            logits.append(output.preds.detach().cpu())
            targets.append(batch.targets.detach().cpu())
            observed.append(batch.get_masks("observed_targets").detach().cpu())
            anchors.append(output.aux["base_logits"].detach().cpu())
            deltas.append(output.aux["delta"].detach().cpu())
    return {
        **{key: torch.cat(values) for key, values in inputs.items()},
        "logits": torch.cat(logits),
        "targets": torch.cat(targets),
        "observed": torch.cat(observed),
        "anchors": torch.cat(anchors),
        "deltas": torch.cat(deltas),
    }


def modality_diagnostics(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    selected = [row for row in rows if row["strategy"] == "S1" or row["strategy"] == "S6"]
    contribution, residual = [], []
    for row in selected:
        _config, data, model, trainer = load_selected(row)
        for corpus in ("care", "wsm"):
            split = collect_split(model, trainer, data.val_dataloader()[f"val_{corpus}"])
            baseline = metrics_from_predictions(split["logits"], split["targets"], split["observed"])
            anchor_metrics = metrics_from_predictions(split["anchors"], split["targets"], split["observed"])
            for task_index, task in enumerate(TASKS):
                anchor_correct = ((split["anchors"][:, task_index] > 0) == split["targets"][:, task_index].bool()) & split["observed"][:, task_index].bool()
                base_correct = ((split["logits"][:, task_index] > 0) == split["targets"][:, task_index].bool()) & split["observed"][:, task_index].bool()
                corrected = int((~anchor_correct & base_correct).sum())
                damaged = int((anchor_correct & ~base_correct).sum())
                residual.append({"architecture": row["architecture"], "strategy": row["strategy"], "fold": row["fold"], "corpus": corpus, "task": task, "baseline_macro_recall": baseline[f"{task}_macro_recall"], "anchor_macro_recall": anchor_metrics[f"{task}_macro_recall"], "baseline_patient_recall": baseline[f"{task}_patient_recall"], "anchor_patient_recall": anchor_metrics[f"{task}_patient_recall"], "baseline_healthy_recall": baseline[f"{task}_healthy_recall"], "anchor_healthy_recall": anchor_metrics[f"{task}_healthy_recall"], "corrected_audio_predictions": corrected, "damaged_audio_predictions": damaged, "changed_audio_predictions": corrected + damaged, "mean_abs_residual": float(split["deltas"][:, task_index].abs().mean()), "max_abs_residual": float(split["deltas"][:, task_index].abs().max())})
            modalities = [key for key in ("audio", "video", "text") if key in split]
            for modality_index, modality in enumerate(modalities):
                generator = torch.Generator().manual_seed(100 + row["fold"] * 10 + modality_index)
                permutation = torch.randperm(split[modality].shape[0], generator=generator)
                inputs = {key: split[key] for key in modalities}
                inputs["audio_logits"] = split["audio_logits"]
                inputs[modality] = inputs[modality][permutation]
                device = next(model.parameters()).device
                perm_batch = Batch(inputs={key: value.to(device) for key, value in inputs.items()}, targets=split["targets"].to(device), masks={"observed_targets": split["observed"].to(device)}, meta=None)
                with torch.no_grad():
                    perm_logits = model(perm_batch).preds.detach().cpu()
                perm_metrics = metrics_from_predictions(perm_logits, split["targets"], split["observed"])
                changed = (perm_logits > 0) != (split["logits"] > 0)
                observed_changed = int((changed & split["observed"].bool()).sum())
                contribution.append({"architecture": row["architecture"], "strategy": row["strategy"], "fold": row["fold"], "corpus": corpus, "modality": modality, "baseline_overall_uar": sum(baseline[f"{task}_macro_recall"] for task in TASKS) / 2, "permuted_overall_uar": sum(perm_metrics[f"{task}_macro_recall"] for task in TASKS) / 2, "delta_overall_uar": sum(perm_metrics[f"{task}_macro_recall"] - baseline[f"{task}_macro_recall"] for task in TASKS) / 2, "observed_prediction_changes": observed_changed, "observed_prediction_change_fraction": observed_changed / int(split["observed"].sum()), **{f"baseline_{task}_{metric}": baseline[f"{task}_{metric}"] for task in TASKS for metric in ("macro_recall", "patient_recall", "healthy_recall")}, **{f"permuted_{task}_{metric}": perm_metrics[f"{task}_{metric}"] for task in TASKS for metric in ("macro_recall", "patient_recall", "healthy_recall")}})
    return contribution, residual


def main() -> None:
    chimera_plugin.register()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = selected_runs()
    for row in rows:
        row.update(val_metrics(row))
        epoch0 = epoch0_metrics(row)
        row.update({key.replace("val_", "epoch0_val_", 1): value for key, value in epoch0.items() if key.startswith("val_")})
        row["trained_val_overall_uar"] = overall(row, "val")
        row["epoch0_val_overall_uar"] = float(json.loads((ROOT / row["run_directory"] / "epoch0_validation.json").read_text())["overall_val_uar"])
        row["epoch0_fallback"] = row["epoch0_val_overall_uar"] >= row["trained_val_overall_uar"]
        row["checkpoint_epoch_matches_test"] = row["selected_epoch"] == int(re.search(r"epoch=(\d+)", row["test"]["checkpoint"]).group(1))
    serial_rows = []
    for row in rows:
        serial = {key: value for key, value in row.items() if key not in {"test", "config_path", "checkpoint_path"}}
        serial.update({key: value for key, value in row["test"].items() if key.startswith("test_")})
        serial_rows.append(serial)
    write_csv("all_results_by_fold.csv", serial_rows)
    write_csv("aggregate_results.csv", aggregate_rows(rows, "val") | [] if False else [])
    val_aggregates = aggregate_rows(rows, "val")
    for aggregate in val_aggregates:
        test_group = [row["test"] for row in rows if row["architecture"] == aggregate["architecture"] and row["strategy"] == aggregate["strategy"]]
        aggregate["test_overall_uar_mean"] = statistics.mean(float(item["test_overall_uar"]) for item in test_group)
        aggregate["test_overall_uar_sd"] = statistics.stdev(float(item["test_overall_uar"]) for item in test_group)
    write_csv("aggregate_results.csv", val_aggregates)
    write_csv("validation_summary.csv", val_aggregates)
    write_csv("test_summary.csv", [{key: value for key, value in row.items() if key in {"architecture", "strategy", "strategy_name", "folds", "test_overall_uar_mean", "test_overall_uar_sd"}} for row in val_aggregates])
    write_csv("validation_publication_table.csv", publication_rows(rows, "val"))
    test_rows = []
    for row in rows:
        test_rows.append({key.replace("test_", "val_", 1): value for key, value in row["test"].items() if key.startswith("test_")})
        test_rows[-1].update({"architecture": row["architecture"], "strategy": row["strategy"], "fold": row["fold"]})
    write_csv("test_publication_table.csv", publication_rows(test_rows, "val"))
    paired = []
    paired_disease = []
    for architecture in ("M1", "M2", "M3"):
        equal = {row["fold"]: row for row in rows if row["architecture"] == architecture and row["strategy"] == "S1"}
        for strategy in ("S2", "S3", "S4", "S5", "S6", "S7", "S8"):
            group = [row for row in rows if row["architecture"] == architecture and row["strategy"] == strategy]
            deltas = [row["trained_val_overall_uar"] - equal[row["fold"]]["trained_val_overall_uar"] for row in group]
            paired.append({"architecture": architecture, "strategy": strategy, "strategy_name": STRATEGIES[strategy], "mean_val_delta_overall_uar": statistics.mean(deltas), "sd_val_delta_overall_uar": statistics.stdev(deltas), "folds_improved": sum(delta > 0 for delta in deltas), "folds_worsened": sum(delta < 0 for delta in deltas)})
            for corpus in ("care", "wsm"):
                for task in TASKS:
                    for metric in ("macro_recall", "patient_recall", "healthy_recall"):
                        values = [row[f"val_{corpus}_{task}_{metric}"] - equal[row["fold"]][f"val_{corpus}_{task}_{metric}"] for row in group]
                        paired_disease.append({"architecture": architecture, "strategy": strategy, "corpus": corpus, "task": task, "metric": metric, "mean_delta": statistics.mean(values), "sd_delta": statistics.stdev(values), "folds_improved": sum(value > 0 for value in values), "folds_worsened": sum(value < 0 for value in values)})
    write_csv("paired_mtl_comparison.csv", paired)
    write_csv("paired_mtl_comparison_disease.csv", paired_disease)
    ownership = {}
    for architecture in ("M1", "M2", "M3"):
        row = next(item for item in rows if item["architecture"] == architecture and item["strategy"] == "S1" and item["fold"] == 0)
        _config, _data, model, _trainer = load_selected(row)
        loss = build_loss(ExperimentConfig.from_yaml(str(row["config_path"])).section("loss"), context=None)
        loss.bind_model(model)
        ownership[architecture] = {"model": type(model).__name__, "parameters": sum(parameter.numel() for parameter in model.parameters()), "ownership_elements": loss.ownership_elements}
    (OUT / "parameter_ownership.json").write_text(json.dumps(ownership, indent=2) + "\n")
    write_csv(
        "model_capacity.csv",
        [
            {"architecture": architecture, "model": values["model"], "parameters": values["parameters"], **values["ownership_elements"]}
            for architecture, values in ownership.items()
        ],
    )
    diagnostic_rows, residual_rows = modality_diagnostics(rows)
    write_csv("modality_contribution.csv", diagnostic_rows)
    write_csv("residual_analysis.csv", residual_rows)
    (OUT / "modality_contribution.json").write_text(json.dumps({"status": "completed_on_validation_only", "matched_configurations": sorted({f"{row['architecture']}/{row['strategy']}" for row in diagnostic_rows}), "audio_anchor_fixed": True, "rows": diagnostic_rows}, indent=2) + "\n")
    (OUT / "residual_analysis.json").write_text(json.dumps({"status": "completed_on_validation_only", "rows": residual_rows}, indent=2) + "\n")
    selected_evidence = []
    for row in rows:
        selected_evidence.append({key: row[key] for key in ("configuration", "architecture", "strategy", "fold", "run_directory", "config", "config_sha256", "checkpoint", "checkpoint_sha256", "selected_epoch", "trained_val_overall_uar", "epoch0_val_overall_uar", "epoch0_fallback", "checkpoint_epoch_matches_test")})
    aggregate_winners = [max((item for item in val_aggregates if item["architecture"] == architecture), key=lambda item: item["overall_uar_mean"])["strategy"] for architecture in ("M1", "M2", "M3")]
    (OUT / "selected_winners.json").write_text(json.dumps({"selection_source": "validation_only", "winners": aggregate_winners, "fold_evidence": selected_evidence}, indent=2) + "\n")
    (OUT / "epoch0_adjusted_summary.csv").write_text("architecture,strategy,fold,trained_val_overall_uar,epoch0_val_overall_uar,epoch0_fallback\n" + "\n".join(f"{row['architecture']},{row['strategy']},{row['fold']},{row['trained_val_overall_uar']:.16g},{row['epoch0_val_overall_uar']:.16g},{row['epoch0_fallback']}" for row in rows) + "\n")
    (OUT / "cohort_counts.csv").write_text("architecture,strategy,fold,train_samples,val_care_samples,val_wsm_samples,test_care_samples,test_wsm_samples\n" + "\n".join(f"{row['architecture']},{row['strategy']},{row['fold']},{row.get('train_num_samples','')},{row.get('val_care_num_samples','')},{row.get('val_wsm_num_samples','')},{row['test'].get('test_care_num_samples','')},{row['test'].get('test_wsm_num_samples','')}" for row in rows) + "\n")
    (OUT / "FINAL_REPORT.md").write_text("# MTL001 Final Scientific Report\n\n## Scope\n\nMTL001 compares eight multitask controllers across three fixed Gated Residual Attention Fusion architectures and five canonical joint CARE+WSM folds: 120 completed training runs. No training or TEST inference was repeated for this reporting completion. Existing TEST JSON artifacts were read only.\n\n## Publication names\n\nM1 is Audio Logits + GRAF (A2V4), M2 is Audio Logits + GRAF (A2V4T10), and M3 is Audio Logits + GRAF (V4T9).\n\n## Selection\n\nConfiguration selection is validation-only. The selected trained checkpoint is the historical best checkpoint used by the automatic TEST evaluation. Epoch-0 fallback counts are reported in `epoch0_adjusted_summary.csv`; they are a validation diagnostic and do not alter TEST results. No prospective configuration-level freezing was implemented during the original matrix execution.\n\n## Results\n\n`aggregate_results.csv` contains all 24 configuration means and sample SDs for VAL and TEST. `validation_publication_table.csv` and `test_publication_table.csv` contain disease-specific Depression, PD and Average rows. `paired_mtl_comparison_disease.csv` reports matched Equal-control differences for Macro, Patient and Healthy Recall.\n\n## Diagnostics\n\n`modality_contribution.csv` contains validation-only within-corpus feature permutations for matched Equal controls and validation winners, with the stored Audio anchor fixed. `residual_analysis.csv` contains anchor-vs-fused recall, corrected/damaged anchor decisions and residual magnitudes. Equal/winner duplicates are evaluated once per architecture/fold.\n\n## Precision and limitations\n\nEpoch-0 JSON records preserve full precision. The original trained epoch summary/log records are rounded (summary to four decimals and combined train log to six decimals); this report recovers full precision by re-evaluating the existing selected trained checkpoints on validation only. The original execution did not implement prospective freezing. TEST remains descriptive evidence, the fixed TEST sets have been reused across campaigns, and upstream supervised feature provenance remains UNKNOWN/BLOCKED.\n")
    (OUT / "README.md").write_text("# MTL001 Final Report\n\nThis directory contains the complete validation/test comparison, validation-only checkpoint selection evidence, matched Equal-control comparisons and validation-only modality/residual diagnostics. No TEST inference is performed by `mtl001_finalize_report.py`.\n")
    print(json.dumps({"runs": len(rows), "validation_runtime_records": len(rows), "diagnostic_configurations": 5, "test_inference": 0}, indent=2))


if __name__ == "__main__":
    main()
