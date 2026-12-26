"""Diagnose TRAIN/VAL prototypes or report VAL-selected experiment results."""

import argparse
from copy import copy
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml
from chimera_ml.training.builders import build_datamodule
from chimera_ml.utils.entrypoints import load_entrypoint_plugins
from sklearn.metrics import average_precision_score, roc_auc_score

from common.carewsm_split_metadata import CORPORA, TARGETS
from fusion.data.carewsm_fusion_dataset import CAREWSMFusionDataset

INDEPENDENT = (
    "llm_g2_v4_audio_anchor_multimodal_corpus_prototype_residual"
    "_participant_balanced_mtl_class_weighting_record"
)
CROSS_TASK = "llm_a2_g2_v4_cross_task_reg001_prototype_residual"
VAL_MONITOR = "val_mean_macro_recall"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/fusion"))
    parser.add_argument("--experiment-dir", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("logs/fusion/multi_prototype_analysis")
    )
    parser.add_argument("--diagnose-prototypes", action="store_true")
    parser.add_argument(
        "--num-prototypes", type=int, nargs="+", choices=(1, 2, 3), default=(1, 2, 3)
    )
    args = parser.parse_args()
    load_entrypoint_plugins()
    root = Path(__file__).resolve().parents[2] / "configs" / "fusion"
    independent_paths = sorted(
        (root / "participant_balanced_mtl").glob(f"{INDEPENDENT}_fold*.yaml")
    )
    cross_paths = sorted(
        (root / "directional_cross_task_prototypes").glob(f"{CROSS_TASK}_fold*.yaml")
    )
    if len(independent_paths) != 5 or len(cross_paths) != 5:
        raise ValueError(
            "Expected five configurations for each single-prototype baseline"
        )

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.diagnose_prototypes:
        clusters = []
        timings = []
        scores_by_group = []
        metrics = []
        for path in independent_paths:
            config = yaml.safe_load(path.read_text())
            params = config["data"]["params"]
            fold = params["fold"]
            for count in args.num_prototypes:
                start = perf_counter()
                data = build_datamodule(
                    config["data"] | {"params": params | {"num_prototypes": count}}
                )
                build_seconds = perf_counter() - start
                prototypes = data.train_dataset.prototypes
                clusters.extend(row | {"fold": fold} for row in prototypes.diagnostics)
                groups = [row for row in prototypes.diagnostics if row["cluster"] == 0]
                timings.append(
                    dict(
                        fold=fold,
                        k=count,
                        train_records=len(data.train_dataset),
                        dataset_seconds=build_seconds,
                        full_cluster_seconds=sum(row["full_seconds"] for row in groups),
                        lopo_cluster_seconds=sum(row["lopo_seconds"] for row in groups),
                        min_class_participants=min(
                            row["participants"] for row in groups
                        ),
                        min_remaining_participants=min(
                            row["participants"] for row in groups
                        )
                        - 1,
                    )
                )
                reductions = ("max",) if count == 1 else ("max", "smooth_max")
                for reduction in reductions:
                    fitted = copy(prototypes)
                    fitted.reduction = reduction
                    for corpus in CORPORA:
                        records = data.populations[f"val_{corpus.lower()}"]
                        dataset = CAREWSMFusionDataset(records, prototypes=fitted)
                        samples = list(dataset)
                        for task_index, task in enumerate(TARGETS):
                            observed = torch.stack(
                                [
                                    sample["meta"]["observed_targets"][task_index]
                                    for sample in samples
                                ]
                            )
                            labels = torch.stack(
                                [sample["targets"][task_index] for sample in samples]
                            )[observed].numpy()
                            for modality in data.modalities:
                                values = torch.stack(
                                    [
                                        sample["inputs"][
                                            f"{modality}_prototype_scores"
                                        ][task_index]
                                        for sample in samples
                                    ]
                                )[observed].numpy()
                                keys = dict(
                                    fold=fold,
                                    k=count,
                                    reduction=reduction,
                                    corpus=corpus,
                                    task=task,
                                    modality=modality,
                                )
                                metrics.append(
                                    keys
                                    | dict(
                                        observed_records=len(labels),
                                        roc_auc=roc_auc_score(labels, values),
                                        average_precision=average_precision_score(
                                            labels, values
                                        ),
                                    )
                                )
                                scores_by_group.append(
                                    pd.DataFrame(
                                        keys | dict(label=labels, score=values)
                                    )
                                )

                print(
                    f"fold={fold}, K={count}: Dataset {build_seconds:.3f}s", flush=True
                )

        pd.DataFrame(clusters).to_csv(output / "train_cluster_stats.csv", index=False)
        pd.DataFrame(timings).to_csv(output / "dataset_timings.csv", index=False)
        pd.DataFrame(metrics).to_csv(output / "val_prototype_metrics.csv", index=False)
        pd.concat(scores_by_group, ignore_index=True).to_csv(
            output / "val_prototype_scores.csv", index=False
        )
        raise SystemExit(0)

    experiment_dir = args.experiment_dir or (root / "multi_prototype_residual")
    experiment_paths = sorted(experiment_dir.glob("*_fold*.yaml"))
    if not experiment_paths:
        raise ValueError(f"No experiment YAML configurations found in {experiment_dir}")

    direct_metrics = [VAL_MONITOR]
    recalls = ("macro_recall", "patient_recall", "healthy_recall")
    for recall in recalls:
        direct_metrics.append(f"test_mean_{recall}")
        for task in TARGETS:
            direct_metrics.append(f"test_mean_{task}_{recall}")
            for corpus in CORPORA:
                direct_metrics.append(f"test_{corpus.lower()}_{task}_{recall}")

    rows = []
    pending = []
    for path in independent_paths + cross_paths + experiment_paths:
        config = yaml.safe_load(path.read_text())
        info = config["experiment_info"]["params"]
        experiment, run = info["experiment_name"], info["run_name"]
        fold = config["data"]["params"]["fold"]
        if experiment == INDEPENDENT:
            mode = "independent"
        elif experiment == CROSS_TASK:
            mode = "cross_task"
        elif config["model"]["name"] == "carewsm_prototype_residual_fusion_model":
            mode = "independent"
        else:
            mode = config["model"]["params"]["fusion_mode"]
            if (
                config["model"]["name"]
                == "carewsm_directional_cross_task_prototype_residual_fusion_model"
                and mode == "bidirectional"
                and config["loss"]["params"].get("lambda_cross") == 0.001
            ):
                mode = "cross_task"

        if mode not in ("independent", "cross_task"):
            raise ValueError(f"No single-prototype baseline for {mode!r} in {path}")

        reference = INDEPENDENT if mode == "independent" else CROSS_TASK
        summaries = sorted((args.logs_dir / experiment).glob(f"{run}*/summary.csv"))
        if not summaries:
            if experiment == reference:
                raise FileNotFoundError(f"Missing baseline summary for {run}")

            pending.append(run)
            continue

        if len(summaries) != 1:
            raise ValueError(f"Multiple summaries for {run}: {summaries}")

        summary_path = summaries[0]
        summary = pd.read_csv(summary_path, sep=";")
        if summary.empty and experiment != reference:
            pending.append(run)
            continue

        checkpoints = sorted(
            (summary_path.parent / "checkpoints").glob(f"epoch=*_{VAL_MONITOR}=*.pt")
        )
        if len(checkpoints) != 1:
            raise ValueError(f"Expected one saved VAL-best checkpoint for {run}")

        checkpoint = checkpoints[0]
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        epoch = payload["epoch"]
        selected = summary.loc[summary["epoch"] == epoch]
        monitor = pd.to_numeric(summary[VAL_MONITOR], errors="raise")
        if len(selected) != 1 or float(selected.iloc[0][VAL_MONITOR]) != monitor.max():
            raise ValueError(f"Checkpoint epoch disagrees with VAL in {summary_path}")

        row = dict(
            experiment=experiment,
            reference=reference,
            fold=fold,
            epoch=epoch,
            checkpoint=str(checkpoint),
        )
        for metric in direct_metrics:
            row[metric] = float(selected.iloc[0][metric])

        if not all(np.isfinite(row[key]) for key in direct_metrics):
            raise ValueError(f"Non-finite selected metrics in {summary_path}")

        for corpus in CORPORA:
            for recall in recalls:
                prefix = f"test_{corpus.lower()}"
                row[f"{prefix}_{recall}"] = sum(
                    row[f"{prefix}_{task}_{recall}"] for task in TARGETS
                ) / len(TARGETS)

        rows.append(row)

    folds = pd.DataFrame(rows)
    metrics = [name for name in folds if name.startswith(("val_", "test_"))]
    references = folds.loc[
        folds["experiment"] == folds["reference"], ["reference", "fold", *metrics]
    ]
    joined = folds.merge(
        references,
        on=["reference", "fold"],
        suffixes=("", "_baseline"),
        validate="many_to_one",
    )
    for metric in metrics:
        joined[f"{metric}_delta"] = joined[metric] - joined.pop(f"{metric}_baseline")

    grouped = joined.groupby("experiment")[
        [name for name in joined if name.startswith(("val_", "test_"))]
    ]
    ranking = (
        grouped.mean().add_suffix("_mean").join(grouped.std(ddof=0).add_suffix("_std"))
    )
    ranking = ranking.loc[grouped.size().eq(5)].sort_values(
        f"{VAL_MONITOR}_mean", ascending=False
    )
    candidates = ~ranking.index.isin((INDEPENDENT, CROSS_TASK))
    ranking.loc[candidates, "val_rank"] = ranking.loc[
        candidates, f"{VAL_MONITOR}_mean"
    ].rank(method="min", ascending=False)
    joined.to_csv(output / "metrics_by_fold.csv", index=False)
    joined.loc[
        joined["fold"].isin((2, 3)),
        [
            "experiment",
            "reference",
            "fold",
            "epoch",
            VAL_MONITOR,
            f"{VAL_MONITOR}_delta",
        ],
    ].sort_values([VAL_MONITOR, "fold"], ascending=[False, True]).to_csv(
        output / "val_fold2_fold3.csv", index=False
    )
    ranking.to_csv(output / "ranking.csv")
    print(
        ranking[
            [
                f"{VAL_MONITOR}_mean",
                "test_mean_macro_recall_mean",
                "test_mean_macro_recall_std",
                "val_rank",
            ]
        ].to_string()
    )
    if pending:
        print(f"Pending {len(pending)} summaries. Only five-fold series are ranked.")

    print(f"Saved metrics and VAL focus to {output}")
