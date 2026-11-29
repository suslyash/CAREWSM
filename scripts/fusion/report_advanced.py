"""Selected-checkpoint evaluation and VAL-selected matched-cohort comparisons."""

from __future__ import annotations

from collections import defaultdict
import json
import math
import statistics

import yaml

from advanced_study import REPORTS, ROOT, RUNTIME, matrix, runtime, trained
from collect_results import (
    COMPONENTS,
    METRICS,
    atomic_write,
    checkpoint,
    sha256,
    write_csv,
)


def evaluate_selected(config_path, directory):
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
    from audio.metrics.carewsm_audio_metrics import CAREWSMAudioClassificationMetric

    chimera_plugin.register()
    selected, epoch, monitor, error = checkpoint(directory)
    if error:
        raise ValueError(error)
    cfg = ExperimentConfig.from_yaml(str(config_path))
    define_seed(5)
    context = BuildContext(config=cfg, stage="eval")
    data = build_datamodule(cfg.section("data"), context=context)
    model = build_model(cfg.section("model"), context=context)
    model.load_state_dict(
        torch.load(selected, map_location="cpu", weights_only=True)["model_state_dict"]
    )
    trainer = Trainer(
        model=model,
        loss_fn=build_loss(cfg.section("loss"), context=context),
        optimizer=None,
        metrics=build_metrics(cfg.get("metrics"), context=context),
        config=build_train_config(cfg.section("train")),
        callbacks=[],
    )
    loaders = data.val_dataloader()
    values = trainer.evaluate(loaders)
    metrics = {
        f"{split}_{component}_{metric}": float(
            values[
                f'{split}_{component.split("_")[0]}/{component.split("_")[1]}/{metric}'
            ]
        )
        for split in ("val", "test")
        for component in COMPONENTS
        for metric in METRICS
    }
    if not all(math.isfinite(v) for v in metrics.values()):
        raise ValueError("Selected checkpoint has nonfinite/missing metrics")
    diagnostics = {}
    model.eval()
    device = next(model.parameters()).device
    for name in ("val_care", "val_wsm"):
        for removed in model.modalities:
            metric = CAREWSMAudioClassificationMetric()
            for batch in loaders[name]:
                batch = trainer._to_device(batch, device)
                batch.inputs[removed] = torch.zeros_like(batch.inputs[removed])
                with torch.no_grad():
                    metric.update(model(batch), batch)
            diagnostics[f"{name}_zero_{removed}"] = {
                k: float(v) for k, v in metric.compute().items()
            }
    # One fixed validation batch measures gate variation without inspecting TEST.
    batch = trainer._to_device(next(iter(loaders["val_care"])), device)
    with torch.no_grad():
        aux = model(batch).aux
    gate_stats = {}
    for key, value in aux.items():
        tensors = value if isinstance(value, dict) else {key: value}
        for label, tensor in tensors.items():
            if "weight" in key or "gate" in key:
                gate_stats[f"{key}/{label}"] = dict(
                    mean=float(tensor.mean()), sample_sd=float(tensor.std(dim=0).mean())
                )
    return dict(
        selected_epoch=epoch,
        selected_val_monitor=monitor,
        checkpoint_sha256=sha256(selected),
        checkpoint_path=str(selected),
        metrics=metrics,
        val_zero_input_ablations=diagnostics,
        val_gate_statistics=gate_stats,
        sample_counts={name: len(rows) for name, rows in data.views.items()},
    )


def add_means(metrics):
    """Compute arithmetic corpus/task means inside each fold, before SD."""
    for split in ("val", "test"):
        for metric in METRICS:
            for task in ("depression", "parkinson"):
                metrics[f"{split}_average_{task}_{metric}"] = statistics.mean(
                    metrics[f"{split}_{corpus}_{task}_{metric}"]
                    for corpus in ("care", "wsm")
                )
            for corpus in ("care", "wsm", "average"):
                metrics[f"{split}_{corpus}_average_{metric}"] = statistics.mean(
                    metrics[f"{split}_{corpus}_{task}_{metric}"]
                    for task in ("depression", "parkinson")
                )
    return metrics


def aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["configuration"]].append(row)
    summaries = []
    for name, group in sorted(grouped.items()):
        if {int(r["fold"]) for r in group} != set(range(5)) or len(group) != 5:
            continue
        item = {
            k: group[0][k]
            for k in ("configuration", "architecture", "features", "modalities")
        }
        for field in group[0]:
            if field.startswith(("val_", "test_")):
                values = [r[field] for r in group]
                item[field + "_mean"] = statistics.mean(values)
                item[field + "_sd"] = statistics.stdev(values)
        summaries.append(item)
    return sorted(
        summaries,
        key=lambda r: (-r["val_average_average_macro_recall_mean"], r["configuration"]),
    )


def paired(rows, summaries):
    audio = next(
        (
            r
            for r in summaries
            if r["architecture"] == "unimodal" and r["modalities"] == "audio"
        ),
        None,
    )
    if audio is None:
        return [], None
    lookup = {(r["configuration"], int(r["fold"])): r for r in rows}
    comparisons = []
    for summary in summaries:
        if summary["architecture"] == "unimodal":
            continue
        name = summary["configuration"]
        item = dict(configuration=name, audio_control=audio["configuration"])
        for split in ("val", "test"):
            fields = [f"{split}_{c}_macro_recall" for c in COMPONENTS]
            fields += [f"{split}_average_average_macro_recall"]
            for field in fields:
                differences = [
                    lookup[(name, f)][field]
                    - lookup[(audio["configuration"], f)][field]
                    for f in range(5)
                ]
                mean, sd = statistics.mean(differences), statistics.stdev(differences)
                item[field + "_paired_differences"] = json.dumps(differences)
                item[field + "_delta_mean"] = mean
                item[field + "_delta_sd"] = sd
                # Descriptive interval: folds share TEST and training participants.
                item[field + "_descriptive_ci95_low"] = mean - 2.776 * sd / math.sqrt(5)
                item[field + "_descriptive_ci95_high"] = mean + 2.776 * sd / math.sqrt(
                    5
                )
        item["val_substantive_improvement"] = item[
            "val_average_average_macro_recall_delta_mean"
        ] >= 0.010 and all(
            item[f"val_{c}_macro_recall_delta_mean"] >= -0.020 for c in COMPONENTS
        )
        item["both_val_and_descriptive_test_improved"] = (
            item["val_average_average_macro_recall_delta_mean"] > 0
            and item["test_average_average_macro_recall_delta_mean"] > 0
        )
        comparisons.append(item)
    return comparisons, audio


def report():
    rows, ledger = [], []
    for entry in matrix():
        name = entry["run_name"]
        result_path = RUNTIME / "launcher" / f"{name}.results.json"
        status = dict(entry, status="PENDING", error="")
        if result_path.is_file():
            result = json.loads(result_path.read_text())
            directory = runtime(name)
            selected, _, _, error = (
                checkpoint(directory)
                if directory
                else (None, None, None, "missing runtime")
            )
            if (
                not trained(directory)
                or error
                or result["checkpoint_sha256"] != sha256(selected)
                or result["identity"]["config_sha256"] != entry["config_sha256"]
            ):
                raise ValueError(f"Result identity mismatch: {name}")
            cfg = yaml.safe_load((ROOT / entry["config"]).read_text())
            row = dict(
                configuration=name.rsplit("__fold", 1)[0],
                architecture=entry["architecture"],
                features=entry["features"],
                modalities="+".join(cfg["data"]["params"]["modalities"]),
                fold=int(entry["fold"]),
                source_commit=result["identity"]["source_commit"],
                config_sha256=entry["config_sha256"],
                checkpoint_sha256=result["checkpoint_sha256"],
                selected_epoch=result["selected_epoch"],
                mlflow_run_id=result["mlflow_run_id"],
                audit_sha256=result["identity"]["audit_sha256"],
                **add_means(result["metrics"]),
            )
            rows.append(row)
            status.update(status="COMPLETED")
        ledger.append(status)
    existing = RUNTIME / "run_ledger.csv"
    if existing.exists():
        import csv

        with existing.open() as handle:
            states = {r["run_name"]: r for r in csv.DictReader(handle)}
        for row in ledger:
            if row["status"] != "COMPLETED" and row["run_name"] in states:
                state = states[row["run_name"]]
                row.update(
                    status=(
                        state["status"] if state["status"] != "COMPLETED" else "FAILED"
                    ),
                    error=state["error"] or "Selected evaluation not yet available",
                )
    REPORTS.mkdir(parents=True, exist_ok=True)
    write_csv(REPORTS / "run_ledger.csv", ledger, list(ledger[0]))
    write_csv(
        REPORTS / "all_results_by_fold.csv",
        rows,
        list(rows[0]) if rows else ["configuration", "fold"],
    )
    summaries = aggregate(rows)
    write_csv(
        REPORTS / "aggregate_results.csv",
        summaries,
        list(summaries[0]) if summaries else ["configuration"],
    )
    for group, filename in [
        ("architecture", "architecture_comparison.csv"),
        ("modalities", "modality_comparison.csv"),
    ]:
        winners = {}
        for row in summaries:
            winners.setdefault(row[group], row)
        write_csv(
            REPORTS / filename,
            list(winners.values()),
            list(summaries[0]) if summaries else [group],
        )
    comparisons, audio = paired(rows, summaries)
    write_csv(
        REPORTS / "matched_audio_comparison.csv",
        comparisons,
        list(comparisons[0]) if comparisons else ["configuration", "audio_control"],
    )
    best = next((r for r in summaries if r["architecture"] != "unimodal"), None)
    lines = [
        "# AV-010 Advanced Fusion Research Report",
        "",
        "**EXPLORATORY: upstream FIT/SELECTION and text shortcut provenance remain unresolved.**",
        "",
        f"Completed selected-checkpoint evaluations: {len(rows)}/355; complete variants: {len(summaries)}/71.",
        "",
        "All model, feature and audio-control selections use five-fold mean VAL Macro Recall only. "
        "TEST is descriptive. Results are not evidence of leakage-free generalization.",
        "",
        "The common cohort requires valid shared_features for all six sources. "
        "The fixed folds, two observed-label masks, equal masked BCE, seed 5 and fixed 50-epoch budget are preserved. "
        "Statistics use sample SD (ddof=1). Paired t intervals are descriptive: folds are not independent, "
        "especially because the fixed TEST sets recur. No significance claim is made.",
        "",
        "Historical audio VAL 0.832530 and TEST 0.788340 are context only; the primary comparator "
        "is the strongest VAL-selected matched audio control. No historical cohort equality is assumed.",
        "",
    ]
    if best and audio:
        comparison = next(
            r for r in comparisons if r["configuration"] == best["configuration"]
        )
        lines += [
            f"Best VAL fusion: `{best['configuration']}`; matched audio: `{audio['configuration']}`.",
            f"VAL delta: {comparison['val_average_average_macro_recall_delta_mean']:+.6f}; "
            f"descriptive TEST delta: {comparison['test_average_average_macro_recall_delta_mean']:+.6f}.",
            f"Both improved: {comparison['both_val_and_descriptive_test_improved']}; "
            f"prespecified substantive VAL criterion: {comparison['val_substantive_improvement']}.",
            "",
        ]
    else:
        lines += [
            "No complete five-fold fusion/audio comparison is available. No improvement is claimed.",
            "",
        ]
    lines += [
        "## VAL-selected configurations",
        "",
        "| Configuration | VAL UAR mean ± SD | Descriptive TEST UAR mean ± SD |",
        "|---|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['configuration']} | {row['val_average_average_macro_recall_mean']:.6f} ± "
            f"{row['val_average_average_macro_recall_sd']:.6f} | "
            f"{row['test_average_average_macro_recall_mean']:.6f} ± "
            f"{row['test_average_average_macro_recall_sd']:.6f} |"
        )
    lines += [
        "",
        "All six metrics and all four corpus/task components are in aggregate_results.csv. "
        "Selected-checkpoint runtime JSON records contain VAL-only zero-input modality ablations "
        "(distribution-shift probes, not retrained missing-modality models) and gate variation on a fixed VAL batch. "
        "They do not authorize extra training or TEST-driven changes.",
        "",
    ]
    atomic_write(REPORTS / "FINAL_RESEARCH_REPORT.md", "\n".join(lines))
    winners = {}
    for row in summaries:
        if row["architecture"] != "unimodal":
            winners.setdefault((row["architecture"], row["modalities"]), row)
    selected_rows = list(winners.values()) + ([audio] if audio else [])
    latex = [
        r"% Exploratory. Configurations selected by five-fold VAL only; TEST descriptive.",
        r"\begin{tabular}{lllrrr}",
        r"Configuration & Split & Task & CARE & WSM & Average \\",
        r"\hline",
    ]
    for row in selected_rows:
        for split in ("val", "test"):
            for task in ("depression", "parkinson", "average"):
                cells = []
                for corpus in ("care", "wsm", "average"):
                    field = f"{split}_{corpus}_{task}_macro_recall"
                    cells.append(
                        f"${row[field + '_mean']:.4f} \\pm {row[field + '_sd']:.4f}$"
                    )
                name = row["configuration"].replace("_", r"\_")
                latex.append(
                    f"{name} & {split.upper()} & {task} & " + " & ".join(cells) + r" \\"
                )
    latex += [r"\end{tabular}", ""]
    atomic_write(REPORTS / "FUSION_PAPER_TABLE.tex", "\n".join(latex))
    print(
        f"Reported {len(rows)}/355 completed runs; {len(summaries)}/71 complete variants"
    )


if __name__ == "__main__":
    report()
