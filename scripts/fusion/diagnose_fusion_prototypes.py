"""Diagnose TRAIN/VAL prototype scores and their complementarity to audio.

PR-AUC is average precision. Positive predictions require a score above zero.
Fold summaries use population standard deviations and exclude undefined ratios.
"""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from torch.nn.functional import cosine_similarity

from common.carewsm_split_metadata import CORPORA, TARGETS
from fusion.data.carewsm_fusion_datamodule import CAREWSMFusionDataModule
from fusion.data.carewsm_fusion_dataset import CAREWSMFusionDataset
from fusion.data.carewsm_fusion_prototypes import (
    CAREWSMFusionPrototypes,
    prototype_record_vector,
)

SERIES = {
    "A2V4T10G1": "llm_a2_v4_t10_g1_audio_anchor",
    "G2V4": "llm_g2_v4_audio_anchor",
}
MODALITY_NAMES = {
    "audio_id21": "A2",
    "video_4": "V4",
    "text_id10": "T10",
    "text_llm_gemma31_audio_modernbert_base": "G1",
    "text_llm_gemma31_audio_text_roberta_base": "G2",
}
METHOD_COLORS = {"Global": "#286398", "Corpus-specific": "#bf601f"}
FOCUS = (("WSM", "depression"), ("CARE", "parkinson"))
CORRECTNESS_GROUPS = {
    "both_correct": ("Both correct", "#337a68"),
    "audio_only_correct": ("Audio only", "#7899bc"),
    "prototype_only_correct": ("Prototype only", "#e7a53f"),
    "both_wrong": ("Both wrong", "#b75658"),
}
GROUP_COLUMNS = ["split", "corpus", "task", "modality", "method"]


if __name__ == "__main__":
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("logs/fusion/prototype_diagnostics")
    )
    parser.add_argument(
        "--compare-val-features",
        type=Path,
        help="Fold 0 YAML of a task-specific series to compare against shared VAL scores.",
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("fusion.data.carewsm_fusion_datamodule")
    logger.setLevel(logging.ERROR)

    if args.compare_val_features is not None:
        fold_zero = args.compare_val_features
        if not fold_zero.name.endswith("_fold0.yaml"):
            parser.error("--compare-val-features requires a _fold0.yaml path")

        prefix = fold_zero.stem.removesuffix("_fold0")
        rows = []
        for fold in range(5):
            path = fold_zero.with_name(f"{prefix}_fold{fold}.yaml")
            params = yaml.safe_load(path.read_text())["data"]["params"]
            if params["fold"] != fold or not params.get("prototype_features"):
                raise ValueError(f"{path} must enable prototypes for fold {fold}")

            if "prototype_feature_keys" not in params:
                raise ValueError(f"{path} must configure task-specific feature keys")

            specific = CAREWSMFusionDataModule(**params)
            shared_params = dict(params)
            del shared_params["prototype_feature_keys"]
            shared = CAREWSMFusionDataModule(**shared_params)
            for corpus in CORPORA:
                split = f"val_{corpus.lower()}"
                shared_data = shared.val_dataset[split]
                specific_data = specific.val_dataset[split]
                if shared_data.records != specific_data.records:
                    raise ValueError(f"Different populations for fold {fold} {split}")

                shared_samples = list(shared_data)
                specific_samples = list(specific_data)
                targets = torch.stack([sample["targets"] for sample in shared_samples])
                observed = torch.stack(
                    [sample["meta"]["observed_targets"] for sample in shared_samples]
                )
                for modality in specific_data.prototypes.modalities:
                    score_key = f"{modality}_prototype_scores"
                    shared_scores = torch.stack(
                        [sample["inputs"][score_key] for sample in shared_samples]
                    )
                    specific_scores = torch.stack(
                        [sample["inputs"][score_key] for sample in specific_samples]
                    )
                    for task_index, task in enumerate(TARGETS):
                        mask = observed[:, task_index]
                        labels = targets[mask, task_index]
                        shared_auc = roc_auc_score(
                            labels, shared_scores[mask, task_index]
                        )
                        specific_auc = roc_auc_score(
                            labels, specific_scores[mask, task_index]
                        )
                        rows.append(
                            {
                                "fold": fold,
                                "corpus": corpus,
                                "modality": modality,
                                "task": task,
                                "feature_key": specific_data.prototypes.feature_keys[
                                    modality
                                ][task],
                                "observed_records": labels.numel(),
                                "shared_roc_auc": shared_auc,
                                "task_specific_roc_auc": specific_auc,
                                "roc_auc_difference": specific_auc - shared_auc,
                            }
                        )

            print(
                f"Fold {fold}: compared shared and task-specific VAL scores", flush=True
            )

        destination = output_dir / "val_feature_roc_auc.csv"
        pd.DataFrame(rows).to_csv(destination, index=False)
        print(f"Saved VAL feature comparison to {destination}")
        raise SystemExit(0)

    scores_by_group: list[pd.DataFrame] = []
    configured_sources: dict[str, tuple[str, ...]] = {}
    population_keys = ("train", "val_care", "val_wsm")
    for fold in range(5):
        populations = {}
        anchor = None
        for combination, series in SERIES.items():
            config_path = Path(
                f"configs/fusion/llm_combinations/{series}"
                f"_prototype_augmented_graf_fold{fold}.yaml"
            )
            config = yaml.safe_load(config_path.read_text())
            params = config["data"]["params"]
            if params["fold"] != fold:
                raise ValueError(f"{config_path} has the wrong fold")

            data = CAREWSMFusionDataModule(**(params | {"prototype_features": False}))
            anchor_modality = config["model"]["params"]["anchor_modality"]
            if anchor is not None and anchor != anchor_modality:
                raise ValueError(f"Different anchor modalities in fold {fold}")

            anchor = anchor_modality
            sources = tuple(data.modalities)
            if configured_sources.setdefault(combination, sources) != sources:
                raise ValueError(
                    f"Different modality sources across folds for {combination}"
                )

            for split in population_keys:
                records = data.populations[split]
                # Combine artifact sources only after verifying identical populations.
                if split not in populations:
                    populations[split] = [
                        record | {"artifact_paths": record["artifact_paths"].copy()}
                        for record in records
                    ]
                    continue

                merged = populations[split]
                if len(merged) != len(records):
                    raise ValueError(
                        f"Fusion populations differ in fold {fold} {split}"
                    )

                for destination, source in zip(merged, records, strict=True):
                    for key, value in source.items():
                        if key != "artifact_paths" and destination[key] != value:
                            raise ValueError(
                                f"Fusion populations differ in fold {fold} {split}: {key}"
                            )

                    for modality, path in source["artifact_paths"].items():
                        if (
                            destination["artifact_paths"].setdefault(modality, path)
                            != path
                        ):
                            raise ValueError(
                                f"Different {modality} artifacts in fold {fold} {split}"
                            )

        modalities: list[str] = []
        for sources in configured_sources.values():
            for modality in sources:
                if modality not in modalities:
                    modalities.append(modality)

        train_records = populations["train"]
        train_dataset = CAREWSMFusionDataset(train_records)
        methods = {}
        for method, scope in (("Global", "global"), ("Corpus-specific", "corpus")):
            try:
                methods[method] = CAREWSMFusionPrototypes(
                    train_dataset, modalities, scope=scope
                )
            except ValueError as exc:
                raise ValueError(f"Fold {fold} {method}: {exc}") from exc

        for corpus in CORPORA:
            corpus_train = [
                record for record in train_records if record["corpus"] == corpus
            ]
            for split, records in (
                ("train", corpus_train),
                ("val", populations[f"val_{corpus.lower()}"]),
            ):
                dataset = CAREWSMFusionDataset(records)
                features = {modality: [] for modality in modalities}
                audio_logits = []
                for index, record in enumerate(records):
                    inputs = dataset[index]["inputs"]
                    audio_logits.append(inputs[f"{anchor}_logits"])
                    for modality in modalities:
                        features[modality].append(
                            prototype_record_vector(
                                inputs[f"{modality}_features"],
                                f"{corpus}/{record['sample_id']} {modality}",
                            )
                        )

                logits = torch.stack(audio_logits)
                participants = [
                    (corpus, record["participant_id"]) for record in records
                ]
                metadata = pd.DataFrame(
                    {
                        "fold": fold,
                        "split": split,
                        "corpus": corpus,
                        "sample_id": [record["sample_id"] for record in records],
                        "participant_id": [
                            record["participant_id"] for record in records
                        ],
                    }
                )
                for modality, vectors in features.items():
                    embeddings = torch.stack(vectors)
                    for index, task in enumerate(TARGETS):
                        labels = [record["targets"][task] for record in records]
                        for method, prototypes in methods.items():
                            similarities = []
                            for label in (1.0, 0.0):
                                group = prototypes.group(modality, task, label, corpus)
                                prototype = prototypes.full[group]
                                if split == "train":
                                    replacements = prototypes.leave_one_out[group]
                                    # Noncontributors leave the full class prototype intact.
                                    prototype = torch.stack(
                                        [
                                            replacements.get(participant, prototype)
                                            for participant in participants
                                        ]
                                    )

                                similarities.append(
                                    cosine_similarity(
                                        embeddings, prototype, dim=-1
                                    ).numpy()
                                )

                            positive, negative = similarities
                            scores_by_group.append(
                                metadata.assign(
                                    task=task,
                                    modality=modality,
                                    method=method,
                                    target=labels,
                                    audio_logit=logits[:, index].numpy(),
                                    cosine_positive=positive,
                                    cosine_negative=negative,
                                    prototype_score=positive - negative,
                                )
                            )

        print(
            f"Fold {fold}: {len(train_records)} TRAIN, "
            f"{len(populations['val_care'])} CARE VAL, "
            f"{len(populations['val_wsm'])} WSM VAL",
            flush=True,
        )

    scores = pd.concat(scores_by_group, ignore_index=True)
    scores.to_csv(output_dir / "record_scores.csv", index=False)
    observed = scores.dropna(subset="target")
    metric_rows = []
    for keys, group in observed.groupby(["fold", *GROUP_COLUMNS], sort=False):
        target = group["target"].to_numpy(dtype=bool)
        score = group["prototype_score"].to_numpy()
        audio = group["audio_logit"].to_numpy()
        prototype_correct = (score > 0) == target
        audio_correct = (audio > 0) == target
        oracle_correct = prototype_correct | audio_correct
        if not target.any() or target.all():
            raise ValueError(
                f"Both observed classes are required for metrics in {keys}"
            )

        row = dict(zip(["fold", *GROUP_COLUMNS], keys, strict=True))
        row.update(
            roc_auc=roc_auc_score(target, score),
            pr_auc_average_precision=average_precision_score(target, score),
            macro_recall=(
                prototype_correct[target].mean() + prototype_correct[~target].mean()
            )
            / 2,
            patient_recall=prototype_correct[target].mean(),
            healthy_recall=prototype_correct[~target].mean(),
            macro_f1=f1_score(target, score > 0, average="macro"),
            observed_records=len(group),
            positive_records=int(target.sum()),
            negative_records=int((~target).sum()),
            positive_participants=group.loc[target, "participant_id"].nunique(),
            negative_participants=group.loc[~target, "participant_id"].nunique(),
            positive_score_mean=score[target].mean(),
            positive_score_std=score[target].std(ddof=0),
            negative_score_mean=score[~target].mean(),
            negative_score_std=score[~target].std(ddof=0),
            pearson_r=(
                np.corrcoef(score, audio)[0, 1]
                if score.std() and audio.std()
                else np.nan
            ),
            audio_roc_auc=roc_auc_score(target, audio),
            audio_macro_recall=(
                audio_correct[target].mean() + audio_correct[~target].mean()
            )
            / 2,
            oracle_macro_recall=(
                oracle_correct[target].mean() + oracle_correct[~target].mean()
            )
            / 2,
        )
        correctness = {
            "both_correct": audio_correct & prototype_correct,
            "audio_only_correct": audio_correct & ~prototype_correct,
            "prototype_only_correct": ~audio_correct & prototype_correct,
            "both_wrong": ~audio_correct & ~prototype_correct,
        }
        for name, mask in correctness.items():
            row[f"{name}_count"] = int(mask.sum())
            row[f"{name}_share"] = mask.mean()

        audio_errors = int((~audio_correct).sum())
        audio_hits = int(audio_correct.sum())
        row["audio_errors_corrected_share"] = (
            row["prototype_only_correct_count"] / audio_errors
            if audio_errors
            else np.nan
        )
        row["audio_hits_broken_share"] = (
            row["audio_only_correct_count"] / audio_hits if audio_hits else np.nan
        )
        metric_rows.append(row)

    metrics = pd.DataFrame(metric_rows).sort_values(["fold", *GROUP_COLUMNS])
    metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    aggregated = metrics.drop(columns="fold").groupby(GROUP_COLUMNS, sort=False)
    mean = aggregated.mean().add_suffix("_mean")
    std = aggregated.std(ddof=0).add_suffix("_std")
    defined_folds = aggregated.count().add_suffix("_defined_folds")
    metrics_summary = pd.concat(
        [aggregated.size().rename("folds"), mean, std, defined_folds], axis=1
    )
    metrics_summary.to_csv(output_dir / "metrics_mean_std.csv")
    modality_rows: list[tuple[str, str, str]] = []
    for combination, sources in configured_sources.items():
        for modality in sources:
            modality_rows.append((combination, modality, MODALITY_NAMES[modality]))

    pd.DataFrame(
        modality_rows,
        columns=["combination", "modality", "short_name"],
    ).to_csv(output_dir / "modality_sources.csv", index=False)

    validation = observed.loc[observed["split"] == "val"]
    validation_metrics = metrics.loc[metrics["split"] == "val"]
    panels = [(corpus, task) for corpus in CORPORA for task in TARGETS]
    names = [MODALITY_NAMES[modality] for modality in modalities]

    fig, axes = plt.subplots(4, len(modalities), figsize=(15, 9), layout="constrained")
    for row_index, (corpus, task) in enumerate(panels):
        for column, modality in enumerate(modalities):
            ax = axes[row_index, column]
            panel = validation.loc[
                (validation["corpus"] == corpus)
                & (validation["task"] == task)
                & (validation["modality"] == modality)
            ]
            bins = np.histogram_bin_edges(panel["prototype_score"], bins=27)
            for method, color in METHOD_COLORS.items():
                for label, style in ((1, "-"), (0, "--")):
                    values = panel.loc[
                        (panel["method"] == method) & (panel["target"] == label),
                        "prototype_score",
                    ]
                    ax.hist(
                        values,
                        bins=bins,
                        histtype="step",
                        density=True,
                        color=color,
                        linestyle=style,
                        label=f"{method}, {'positive' if label else 'negative'}",
                    )

            ax.axvline(0, color="0.5", linewidth=0.8)
            if row_index == 0:
                ax.set_title(names[column])

            if column == 0:
                ax.set_ylabel(f"{corpus} {task.title()}\nDensity")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    axes[-1, len(modalities) // 2].set_xlabel("Prototype score")
    fig.suptitle("VAL score distributions across held-out folds")
    fig.savefig(output_dir / "score_distributions.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, (corpus, task) in zip(axes.flat, panels, strict=True):
        panel = validation_metrics.loc[
            (validation_metrics["corpus"] == corpus)
            & (validation_metrics["task"] == task)
        ]
        aucs = panel.pivot(
            index=["modality", "fold"], columns="method", values="roc_auc"
        )
        deltas = aucs["Corpus-specific"] - aucs["Global"]
        for index, modality in enumerate(modalities):
            values = deltas.loc[modality]
            ax.scatter(values, np.full(len(values), index), color="0.65", s=18)
            ax.errorbar(
                values.mean(),
                index,
                xerr=values.std(ddof=0),
                fmt="o",
                capsize=3,
                color=METHOD_COLORS["Corpus-specific"],
            )

        ax.axvline(0, linewidth=1, color="0.45")
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        ax.set_title(f"{corpus} {task.title()}")

    fig.supxlabel("ROC-AUC difference (Corpus-specific − Global)")
    fig.suptitle("Paired VAL comparison · five folds and mean ± population SD")
    fig.savefig(output_dir / "prototype_method_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(modalities), figsize=(15, 6), layout="constrained")
    grid = np.linspace(0, 1, 201)
    for row_index, (corpus, task) in enumerate(FOCUS):
        for column, modality in enumerate(modalities):
            ax = axes[row_index, column]
            panel = validation.loc[
                (validation["corpus"] == corpus)
                & (validation["task"] == task)
                & (validation["modality"] == modality)
                & validation["fold"].isin((2, 3))
            ]
            for name, color in (("Audio anchor", "0.35"), *METHOD_COLORS.items()):
                method = "Global" if name == "Audio anchor" else name
                score_column = (
                    "audio_logit" if name == "Audio anchor" else "prototype_score"
                )
                curves = []
                for _, group in panel.loc[panel["method"] == method].groupby("fold"):
                    fpr, tpr, _ = roc_curve(group["target"], group[score_column])
                    curves.append(np.interp(grid, fpr, tpr))

                ax.plot(
                    grid,
                    np.mean(curves, axis=0),
                    label=name,
                    color=color,
                    linewidth=1.5,
                )

            ax.plot((0, 1), (0, 1), linestyle=":", color="0.6")
            ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
            if row_index == 0:
                ax.set_title(names[column])

            if column == 0:
                ax.set_ylabel(f"{corpus} {task.title()}\nTrue positive rate")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    axes[-1, len(modalities) // 2].set_xlabel("False positive rate")
    fig.suptitle("Mean VAL ROC curves · folds 2 and 3")
    fig.savefig(output_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for row_index, (corpus, task) in enumerate(FOCUS):
        for column, fold in enumerate((2, 3)):
            ax = axes[row_index, column]
            panel = validation_metrics.loc[
                (validation_metrics["corpus"] == corpus)
                & (validation_metrics["task"] == task)
                & (validation_metrics["fold"] == fold)
            ].set_index(["modality", "method"])
            offsets = np.arange(len(modalities))
            for method, shift in (("Global", -0.19), ("Corpus-specific", 0.19)):
                values = panel.xs(method, level="method").loc[modalities]
                left = np.zeros(len(modalities))
                for key, (label, color) in CORRECTNESS_GROUPS.items():
                    shares = values[f"{key}_share"].to_numpy()
                    ax.barh(
                        offsets + shift,
                        shares,
                        left=left,
                        height=0.34,
                        color=color,
                        label=label if method == "Global" else None,
                        hatch="///" if method == "Corpus-specific" else None,
                        edgecolor="white",
                        linewidth=0.3,
                    )
                    left += shares

            ax.set(yticks=offsets, yticklabels=names, xlim=(0, 1))
            ax.invert_yaxis()
            ax.set_title(f"{corpus} {task.title()} · fold {fold}")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    for ax in axes[-1]:
        ax.set_xlabel("Share of observed VAL recordings")

    fig.suptitle("Complementarity to audio · Global (solid), Corpus-specific (hatched)")
    fig.savefig(output_dir / "audio_complementarity.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout="constrained")
    for row_index, method in enumerate(METHOD_COLORS):
        for column, (corpus, task) in enumerate(panels):
            ax = axes[row_index, column]
            panel = validation_metrics.loc[
                (validation_metrics["method"] == method)
                & (validation_metrics["corpus"] == corpus)
                & (validation_metrics["task"] == task)
            ]
            grid = panel.pivot(index="modality", columns="fold", values="roc_auc").loc[
                modalities
            ]
            image = ax.imshow(grid, vmin=0.0, vmax=1.0, cmap="RdBu", aspect="auto")
            for (row, fold), value in np.ndenumerate(grid.to_numpy()):
                text_color = "white" if value >= 0.8 or value <= 0.2 else "black"
                ax.text(
                    fold,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color=text_color,
                )

            ax.set(xticks=range(5), yticks=range(len(names)), yticklabels=names)
            if row_index == 0:
                ax.set_title(f"{corpus} {task.title()}")

            if column == 0:
                ax.set_ylabel(method)

    fig.colorbar(image, ax=axes, label="ROC-AUC", shrink=0.84)
    fig.supxlabel("Fold")
    fig.suptitle("VAL ROC-AUC by modality and fold")
    fig.savefig(output_dir / "roc_auc_heatmap.png", dpi=150)
    plt.close(fig)
    print(f"Saved diagnostics to {output_dir}")
