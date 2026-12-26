"""Report checkpoint-aligned fold metrics and prototype fusion weights."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from chimera_ml.training.builders import build_model
from chimera_ml.utils.entrypoints import load_entrypoint_plugins

from common.carewsm_split_metadata import CORPORA, TARGETS
from fusion.models.carewsm_shared_prototype_residual_fusion_model import (
    CAREWSMSharedPrototypeResidualFusionModel,
)

BASELINE = (
    "llm_g2_v4_audio_anchor_multimodal_corpus_prototype_residual"
    "_participant_balanced_mtl_class_weighting_record"
)
VAL_MONITOR = "val_mean_macro_recall"
RECALL_NAMES = ("macro_recall", "patient_recall", "healthy_recall")
PARAMETER_AXES = {
    "bias": ("corpus", "task"),
    "alpha": ("corpus", "task"),
    "prototype_weights": ("corpus", "task", "feature"),
    "w_shared": ("feature",),
    "w_corpus": ("corpus", "feature"),
    "w_task": ("task", "feature"),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/fusion"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("logs/fusion/shared_prototype_residual_analysis"),
    )
    args = parser.parse_args()
    load_entrypoint_plugins()

    config_root = Path(__file__).resolve().parents[2] / "configs" / "fusion"
    baseline_paths = sorted(
        (config_root / "participant_balanced_mtl").glob(f"{BASELINE}_fold*.yaml")
    )
    experiment_paths = sorted(
        (config_root / "shared_prototype_residual").glob("*_fold*.yaml")
    )
    if len(baseline_paths) != 5 or len(experiment_paths) != 35:
        raise ValueError(
            "Expected five baseline and 35 shared prototype residual YAML files"
        )

    direct_metrics = [VAL_MONITOR]
    for recall in RECALL_NAMES:
        direct_metrics.append(f"test_mean_{recall}")
        for task in TARGETS:
            direct_metrics.append(f"test_mean_{task}_{recall}")
            for corpus in CORPORA:
                direct_metrics.append(f"test_{corpus.lower()}_{task}_{recall}")

    fold_rows = []
    weight_rows = []
    pending = []
    for path in baseline_paths + experiment_paths:
        config = yaml.safe_load(path.read_text())
        info = config["experiment_info"]["params"]
        experiment, run = info["experiment_name"], info["run_name"]
        fold = config["data"]["params"]["fold"]
        matches = sorted((args.logs_dir / experiment).glob(f"{run}*/summary.csv"))
        if not matches:
            if experiment == BASELINE:
                raise FileNotFoundError(f"Missing baseline summary for {run}")

            pending.append(run)
            continue

        if len(matches) != 1:
            raise ValueError(f"Multiple run summaries for {run}: {matches}")

        summary_path = matches[0]
        summary = pd.read_csv(summary_path, sep=";")
        if summary.empty and experiment != BASELINE:
            pending.append(run)
            continue

        checkpoints = sorted(
            (summary_path.parent / "checkpoints").glob(f"epoch=*_{VAL_MONITOR}=*.pt")
        )
        if len(checkpoints) != 1:
            raise ValueError(
                f"Expected one saved VAL-best checkpoint in {summary_path.parent}"
            )

        checkpoint = checkpoints[0]
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        epoch = payload["epoch"]
        monitor = pd.to_numeric(summary[VAL_MONITOR], errors="raise")
        selected = summary.loc[summary["epoch"] == epoch]
        # Checkpoint selection uses unrounded validation values; the CSV may tie.
        if len(selected) != 1 or float(selected.iloc[0][VAL_MONITOR]) != monitor.max():
            raise ValueError(
                f"{checkpoint} disagrees with the VAL maximum in {summary_path}"
            )

        row = dict(
            experiment=experiment, fold=fold, epoch=epoch, checkpoint=str(checkpoint)
        )
        for metric in direct_metrics:
            row[metric] = float(selected.iloc[0][metric])

        for corpus in CORPORA:
            for recall in RECALL_NAMES:
                corpus_key = f"test_{corpus.lower()}"
                row[f"{corpus_key}_{recall}"] = sum(
                    row[f"{corpus_key}_{task}_{recall}"] for task in TARGETS
                ) / len(TARGETS)

        if not all(np.isfinite(row[key]) for key in direct_metrics):
            raise ValueError(f"Non-finite selected metrics in {summary_path}")

        fold_rows.append(row)

        model = build_model(config["model"])
        model.load_state_dict(payload["model_state_dict"])
        modalities = model.prototype_modalities
        with torch.no_grad():
            if isinstance(model, CAREWSMSharedPrototypeResidualFusionModel):
                weights = model.fusion_weights()
                if model.alpha is not None:
                    weights = weights * model.alpha[..., None]
            else:
                weights = model.prototype_weights

            feature_labels = [("own", modality) for modality in modalities]
            if weights.shape[-1] == 2 * len(modalities):
                feature_labels.extend(("opposite", modality) for modality in modalities)

            axes = {"corpus": CORPORA, "task": TARGETS, "feature": feature_labels}
            parameters = dict(model.named_parameters())
            parameters["effective_weight"] = weights
            for name, parameter in parameters.items():
                names = (
                    PARAMETER_AXES[name]
                    if name != "effective_weight"
                    else ("corpus", "task", "feature")
                )
                for indices in np.ndindex(tuple(parameter.shape)):
                    entry = dict(
                        experiment=experiment,
                        fold=fold,
                        epoch=epoch,
                        parameter="b" if name == "bias" else name,
                        value=parameter[indices].item(),
                    )
                    for axis, index in zip(names, indices, strict=True):
                        if axis == "feature":
                            entry["prototype_side"], entry["modality"] = feature_labels[
                                index
                            ]
                        else:
                            entry[axis] = axes[axis][index]

                    if name == "effective_weight":
                        task_index = indices[1]
                        source_task = (
                            task_index
                            if entry["prototype_side"] == "own"
                            else 1 - task_index
                        )
                        entry["prototype_task"] = TARGETS[source_task]

                    weight_rows.append(entry)

    folds = pd.DataFrame(fold_rows)
    metric_names = [name for name in folds if name.startswith(("val_", "test_"))]
    baseline = folds.loc[folds["experiment"] == BASELINE].set_index("fold")
    for metric in metric_names:
        folds[f"{metric}_delta_vs_baseline"] = folds[metric] - folds["fold"].map(
            baseline[metric]
        )

    all_metrics = [name for name in folds if name.startswith(("val_", "test_"))]
    grouped = folds.groupby("experiment")[all_metrics]
    complete = grouped.size().eq(5)
    ranking = (
        grouped.mean()
        .add_suffix("_mean")
        .join(grouped.std(ddof=0).add_suffix("_std"))
        .loc[complete]
    )
    ranking = ranking.sort_values(f"{VAL_MONITOR}_mean", ascending=False, kind="stable")
    candidates = ranking.index != BASELINE
    ranking.loc[candidates, "val_rank"] = (
        ranking.loc[candidates, f"{VAL_MONITOR}_mean"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.output_dir / "metrics_by_fold.csv", index=False)
    ranking.to_csv(args.output_dir / "ranking.csv")
    pd.DataFrame(weight_rows).to_csv(
        args.output_dir / "checkpoint_weights.csv", index=False
    )

    for name, row in ranking.iterrows():
        rank = "baseline" if name == BASELINE else str(int(row["val_rank"]))
        print(f"{rank}  {name}")
        for metric in (
            VAL_MONITOR,
            "test_mean_macro_recall",
            "test_mean_patient_recall",
            "test_mean_healthy_recall",
        ):
            print(
                f"  {metric}: {100*row[f'{metric}_mean']:.3f} ± {100*row[f'{metric}_std']:.3f}%"
                f"  (Δ baseline {100*row[f'{metric}_delta_vs_baseline_mean']:+.3f} pp)"
            )

    if pending:
        print(
            f"Pending {len(pending)} run summaries. Ranking includes only complete five-fold series."
        )

    print(f"Saved fold metrics, ranking and checkpoint weights to {args.output_dir}")
