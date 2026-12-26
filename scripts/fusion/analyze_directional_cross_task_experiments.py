"""Analyze VAL-selected runs and replay cross-task contributions on VAL."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from chimera_ml.core.batch import Batch
from chimera_ml.training.builders import build_datamodule, build_model
from chimera_ml.utils.entrypoints import load_entrypoint_plugins

from common.carewsm_split_metadata import CORPORA, TARGETS

INDEPENDENT = (
    "llm_g2_v4_audio_anchor_multimodal_corpus_prototype_residual"
    "_participant_balanced_mtl_class_weighting_record"
)
BIDIRECTIONAL = "llm_a2_g2_v4_cross_task_prototype_residual"
VAL_MONITOR = "val_mean_macro_recall"
RECALL_NAMES = ("macro_recall", "patient_recall", "healthy_recall")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/fusion"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("logs/fusion/directional_cross_task_analysis"),
    )
    args = parser.parse_args()
    load_entrypoint_plugins()

    config_root = Path(__file__).resolve().parents[2] / "configs" / "fusion"
    independent_paths = sorted(
        (config_root / "participant_balanced_mtl").glob(f"{INDEPENDENT}_fold*.yaml")
    )
    bidirectional_paths = sorted(
        (config_root / "shared_prototype_residual").glob(f"{BIDIRECTIONAL}_fold*.yaml")
    )
    experiment_paths = sorted(
        (config_root / "directional_cross_task_prototypes").glob("*_fold*.yaml")
    )
    if (len(independent_paths), len(bidirectional_paths), len(experiment_paths)) != (
        5,
        5,
        30,
    ):
        raise ValueError("Expected five YAMLs per baseline and 30 directional YAMLs")

    metrics = [VAL_MONITOR]
    for recall in RECALL_NAMES:
        metrics.append(f"test_mean_{recall}")
        for task in TARGETS:
            metrics.append(f"test_mean_{task}_{recall}")
            for corpus in CORPORA:
                metrics.append(f"test_{corpus.lower()}_{task}_{recall}")

    folds = []
    coefficients = []
    norms = []
    residuals = []
    contributions = []
    gates = []
    val_batches: dict[tuple[int, str], Batch] = {}
    pending = []
    for path in independent_paths + bidirectional_paths + experiment_paths:
        config = yaml.safe_load(path.read_text())
        info = config["experiment_info"]["params"]
        experiment, run = info["experiment_name"], info["run_name"]
        fold = config["data"]["params"]["fold"]
        matches = sorted((args.logs_dir / experiment).glob(f"{run}*/summary.csv"))
        if not matches:
            if experiment in (INDEPENDENT, BIDIRECTIONAL):
                raise FileNotFoundError(f"Missing baseline summary for {run}")

            pending.append(run)
            continue

        if len(matches) != 1:
            raise ValueError(f"Multiple run summaries for {run}: {matches}")

        summary_path = matches[0]
        summary = pd.read_csv(summary_path, sep=";")
        if summary.empty and experiment not in (INDEPENDENT, BIDIRECTIONAL):
            pending.append(run)
            continue

        monitor = pd.to_numeric(summary[VAL_MONITOR], errors="raise")
        checkpoints = sorted(
            (summary_path.parent / "checkpoints").glob(f"epoch=*_{VAL_MONITOR}=*.pt")
        )
        if len(checkpoints) > 1:
            raise ValueError(f"Multiple VAL-best checkpoints for {run}: {checkpoints}")

        model = None
        if checkpoints:
            payload = torch.load(checkpoints[0], map_location="cpu", weights_only=True)
            selected = summary.loc[summary["epoch"] == payload["epoch"]]
            model = build_model(config["model"])
            model.load_state_dict(payload["model_state_dict"])
            model.eval()
        else:
            print(
                f"No VAL-best checkpoint for {run}; weights and VAL contributions unavailable."
            )
            selected = summary.loc[monitor == monitor.max()].nsmallest(1, "epoch")

        # Use the checkpoint epoch to break any ties caused by rounded CSV values.
        if len(selected) != 1 or float(selected.iloc[0][VAL_MONITOR]) != monitor.max():
            raise ValueError(f"Invalid VAL-best epoch in {summary_path}")

        epoch = int(selected.iloc[0]["epoch"])
        row = dict(
            experiment=experiment,
            fold=fold,
            epoch=epoch,
            checkpoint_available=model is not None,
        )
        for metric in metrics:
            row[metric] = float(selected.iloc[0][metric])

        if not all(np.isfinite(row[key]) for key in metrics):
            raise ValueError(f"Non-finite selected metrics in {summary_path}")

        for corpus in CORPORA:
            for recall in RECALL_NAMES:
                prefix = f"test_{corpus.lower()}"
                row[f"{prefix}_{recall}"] = sum(
                    row[f"{prefix}_{task}_{recall}"] for task in TARGETS
                ) / len(TARGETS)

        folds.append(row)
        if model is None:
            continue

        modalities = model.prototype_modalities
        with torch.no_grad():
            if experiment == INDEPENDENT:
                own = model.prototype_weights
                cross = None
                cross_targets = ()
                alpha = None
            elif experiment == BIDIRECTIONAL:
                own, cross = model.prototype_weights.split(len(modalities), dim=-1)
                cross_targets = (0, 1)
                alpha = None
            else:
                own, cross = model.w_own, model.w_cross
                cross_targets, alpha = model.cross_targets, model.alpha

            for corpus_index, corpus in enumerate(CORPORA):
                for task_index, task in enumerate(TARGETS):
                    identity = dict(
                        experiment=experiment,
                        fold=fold,
                        epoch=epoch,
                        corpus=corpus,
                        task=task,
                    )
                    coefficients.append(
                        identity
                        | {
                            "component": "bias",
                            "coefficient": model.bias[corpus_index, task_index].item(),
                        }
                    )
                    if alpha is not None:
                        coefficients.append(
                            identity
                            | {
                                "component": "alpha",
                                "coefficient": alpha[corpus_index, task_index].item(),
                            }
                        )

                    vectors = {"own": own[corpus_index, task_index]}
                    if task_index in cross_targets:
                        vectors["cross"] = cross[
                            corpus_index, cross_targets.index(task_index)
                        ]

                    for side, vector in vectors.items():
                        source = task if side == "own" else TARGETS[1 - task_index]
                        norms.append(
                            identity
                            | {"component": side, "l2_norm": vector.norm().item()}
                        )
                        for modality, coefficient in zip(
                            modalities, vector.tolist(), strict=True
                        ):
                            coefficients.append(
                                identity
                                | dict(
                                    component=side,
                                    source_task=source,
                                    modality=modality,
                                    coefficient=coefficient,
                                )
                            )

            if experiment != BIDIRECTIONAL and alpha is None:
                continue

            if (fold, CORPORA[0]) not in val_batches:
                params = config["data"]["params"]
                data = build_datamodule(
                    {"name": config["data"]["name"], "params": params}
                )
                for corpus in CORPORA:
                    val_batches[fold, corpus] = data.collate_fn(
                        list(data.val_dataset[f"val_{corpus.lower()}"])
                    )

            for corpus_index, corpus in enumerate(CORPORA):
                batch = val_batches[fold, corpus]
                if experiment == BIDIRECTIONAL:
                    scores = torch.stack(
                        [
                            batch.inputs[f"{name}_prototype_scores"]
                            for name in modalities
                        ],
                        dim=-1,
                    )
                    own_values = scores * own[corpus_index]
                    cross_values = scores.flip(dims=(1,)) * cross[corpus_index]
                    own_delta = own_values.sum(dim=-1).numpy()
                    cross_delta = cross_values.sum(dim=-1).numpy()
                    for task_index, task in enumerate(TARGETS):
                        keys = dict(fold=fold, corpus=corpus, task=task)
                        residuals.append(
                            pd.DataFrame(
                                keys
                                | {
                                    "own_residual": own_delta[:, task_index],
                                    "cross_residual": cross_delta[:, task_index],
                                }
                            )
                        )
                        for side, values in (
                            ("own", own_values),
                            ("cross", cross_values),
                        ):
                            for index, modality in enumerate(modalities):
                                contributions.append(
                                    pd.DataFrame(
                                        keys
                                        | dict(
                                            component=side,
                                            modality=modality,
                                            contribution=values[
                                                :, task_index, index
                                            ].numpy(),
                                        )
                                    )
                                )
                else:
                    aux = model(batch).aux
                    for task_index, task in enumerate(TARGETS):
                        gates.append(
                            pd.DataFrame(
                                dict(
                                    experiment=experiment,
                                    fold=fold,
                                    corpus=corpus,
                                    task=task,
                                    confidence=aux["confidence"][:, task_index].numpy(),
                                    gate=aux["gate"][:, task_index].numpy(),
                                )
                            )
                        )

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    by_fold = pd.DataFrame(folds)
    metric_columns = [name for name in by_fold if name.startswith(("val_", "test_"))]
    for suffix, baseline in (
        ("independent", INDEPENDENT),
        ("bidirectional", BIDIRECTIONAL),
    ):
        reference = by_fold.loc[by_fold["experiment"] == baseline].set_index("fold")
        for key in metric_columns:
            by_fold[f"{key}_delta_vs_{suffix}"] = by_fold[key] - by_fold["fold"].map(
                reference[key]
            )

    by_fold.to_csv(output / "metrics_by_fold.csv", index=False)
    grouped = by_fold.groupby("experiment")[
        [name for name in by_fold if name.startswith(("val_", "test_"))]
    ]
    ranking = (
        grouped.mean().add_suffix("_mean").join(grouped.std(ddof=0).add_suffix("_std"))
    )
    ranking = ranking.loc[grouped.size().eq(5)].sort_values(
        f"{VAL_MONITOR}_mean", ascending=False
    )
    candidates = ~ranking.index.isin((INDEPENDENT, BIDIRECTIONAL))
    ranking.loc[candidates, "val_rank"] = ranking.loc[
        candidates, f"{VAL_MONITOR}_mean"
    ].rank(method="min", ascending=False)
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

    coefficient_table = pd.DataFrame(coefficients)
    coefficient_table.to_csv(output / "checkpoint_weights.csv", index=False)
    pd.DataFrame(norms).to_csv(output / "weight_norms.csv", index=False)
    if coefficients:
        legacy = coefficient_table[
            coefficient_table["experiment"] == BIDIRECTIONAL
        ].copy()
        legacy["sign"] = np.sign(legacy["coefficient"])
        signs = legacy.groupby(
            ["corpus", "task", "component", "source_task", "modality"], dropna=False
        )
        signs.agg(
            folds=("fold", "size"),
            mean=("coefficient", "mean"),
            std=("coefficient", lambda values: values.std(ddof=0)),
            positive_folds=("sign", lambda values: (values > 0).sum()),
            negative_folds=("sign", lambda values: (values < 0).sum()),
            zero_folds=("sign", lambda values: (values == 0).sum()),
        ).to_csv(output / "baseline_coefficient_stats.csv")

    if residuals:
        residual_table = pd.concat(residuals, ignore_index=True)
        residual_table.to_csv(output / "baseline_val_residuals.csv", index=False)
        summary = residual_table.groupby(["fold", "corpus", "task"])[
            ["own_residual", "cross_residual"]
        ].agg(
            [
                "mean",
                lambda values: values.std(ddof=0),
                "min",
                "median",
                "max",
                lambda values: values.abs().mean(),
            ],
        )
        summary.columns = [
            f"{side}_{stat}"
            for side in ("own", "cross")
            for stat in ("mean", "std", "min", "median", "max", "mean_abs")
        ]
        summary["cross_to_own_mean_abs"] = summary["cross_mean_abs"] / summary[
            "own_mean_abs"
        ].replace(0, np.nan)
        summary.to_csv(output / "baseline_val_residual_stats.csv")
        contribution_table = pd.concat(contributions, ignore_index=True)
        contribution_table.groupby(
            ["fold", "corpus", "task", "component", "modality"]
        ).agg(
            mean=("contribution", "mean"),
            std=("contribution", lambda values: values.std(ddof=0)),
            mean_abs=("contribution", lambda values: values.abs().mean()),
        ).to_csv(
            output / "baseline_val_contribution_stats.csv"
        )

    if gates:
        gate_table = pd.concat(gates, ignore_index=True)
        gate_keys = ["experiment", "fold", "corpus", "task"]
        grouping = gate_table.groupby(gate_keys)
        stats = grouping["gate"].agg(
            mean="mean", std=lambda values: values.std(ddof=0), min="min", max="max"
        )
        correlation = (
            grouping[["confidence", "gate"]].corr().xs("confidence", level=-1)["gate"]
        )
        stats["confidence_pearson_r"] = correlation
        stats.to_csv(output / "val_gate_stats.csv")
        gate_table["confidence_bin"] = pd.cut(
            gate_table["confidence"], bins=np.linspace(0, 1, 6), include_lowest=True
        )
        gate_table.groupby(gate_keys + ["confidence_bin"], observed=True).agg(
            records=("gate", "size"),
            confidence_mean=("confidence", "mean"),
            gate_mean=("gate", "mean"),
            gate_std=("gate", lambda values: values.std(ddof=0)),
        ).to_csv(output / "val_gate_by_confidence.csv")

    print(f"Saved metrics, coefficients and available VAL diagnostics to {output}")
