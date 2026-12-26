"""Measure robust centers on TRAIN and prototype discrimination on held-out VAL."""

import argparse
import logging
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
import yaml
from chimera_ml.training.builders import build_datamodule
from chimera_ml.utils.entrypoints import load_entrypoint_plugins
from sklearn.metrics import average_precision_score, roc_auc_score

from common.carewsm_split_metadata import CORPORA, TARGETS

BASELINE = (
    "llm_g2_v4_audio_anchor_multimodal_corpus_prototype_residual"
    "_participant_balanced_mtl_class_weighting_record"
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fold", type=int, nargs="+", choices=range(5), default=list(range(5))
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("logs/fusion/robust_prototype_analysis")
    )
    args = parser.parse_args()
    load_entrypoint_plugins()
    logging.getLogger("fusion.data.carewsm_fusion_datamodule").setLevel(logging.ERROR)
    root = Path(__file__).resolve().parents[2] / "configs" / "fusion"
    groups = []
    weights = []
    metrics = []
    timings = []
    failures = []
    for fold in sorted(set(args.fold)):
        path = root / "participant_balanced_mtl" / f"{BASELINE}_fold{fold}.yaml"
        baseline = yaml.safe_load(path.read_text())["data"]
        variants = {
            "mean": baseline
            | {"params": baseline["params"] | {"prototype_estimator": "mean"}}
        }
        for path in sorted(
            (root / "robust_prototype_residual").glob(f"*_independent_fold{fold}.yaml")
        ):
            name = path.stem.removeprefix("llm_a2_g2_v4_robust_").removesuffix(
                f"_independent_fold{fold}"
            )
            variants[name] = yaml.safe_load(path.read_text())["data"]

        if len(variants) != 8:
            raise ValueError(f"Expected eight prototype variants on fold {fold}")

        reference = build_datamodule(
            baseline | {"params": baseline["params"] | {"prototype_features": False}}
        )
        for variant, config in variants.items():
            start = perf_counter()
            try:
                data = build_datamodule(config)
            except ValueError as exc:
                failures.append(
                    dict(
                        fold=fold, variant=variant, convergence="failed", error=str(exc)
                    )
                )
                print(f"fold={fold}, {variant}: FAILED: {exc}", flush=True)
                continue

            seconds = perf_counter() - start
            if data.populations != reference.populations:
                raise ValueError(f"Different populations for {variant} fold {fold}")

            prototypes = data.train_dataset.prototypes
            diagnostics = prototypes.diagnostics
            groups.extend(row | dict(fold=fold, variant=variant) for row in diagnostics)
            weights.extend(
                row | dict(fold=fold, variant=variant)
                for row in prototypes.huber_weights
            )
            timings.append(
                dict(
                    fold=fold,
                    variant=variant,
                    train_records=len(data.train_dataset),
                    dataset_seconds=seconds,
                    full_center_seconds=sum(row["full_seconds"] for row in diagnostics),
                    lopo_center_seconds=sum(row["lopo_seconds"] for row in diagnostics),
                )
            )
            counts = {
                (row["corpus"], row["modality"], row["task"], row["label"]): row[
                    "participants"
                ]
                for row in diagnostics
            }
            for corpus in CORPORA:
                samples = list(data.val_dataset[f"val_{corpus.lower()}"])
                targets = torch.stack([sample["targets"] for sample in samples])
                observed = torch.stack(
                    [sample["meta"]["observed_targets"] for sample in samples]
                )
                for modality in data.modalities:
                    scores = torch.stack(
                        [
                            sample["inputs"][f"{modality}_prototype_scores"]
                            for sample in samples
                        ]
                    )
                    for index, task in enumerate(TARGETS):
                        mask = observed[:, index]
                        labels, values = targets[mask, index], scores[mask, index]
                        row = dict(
                            fold=fold,
                            variant=variant,
                            corpus=corpus,
                            task=task,
                            modality=modality,
                            min_class_train_participants=min(
                                counts[corpus, modality, task, 0],
                                counts[corpus, modality, task, 1],
                            ),
                            roc_auc=roc_auc_score(labels, values),
                            average_precision=average_precision_score(labels, values),
                        )
                        for label, suffix in ((0, "negative"), (1, "positive")):
                            group = values[labels == label]
                            row[f"{suffix}_records"] = len(group)
                            row[f"{suffix}_mean"] = group.mean().item()
                            row[f"{suffix}_std"] = group.std(unbiased=False).item()
                            row[f"{suffix}_p10"] = group.quantile(0.1).item()
                            row[f"{suffix}_median"] = group.quantile(0.5).item()
                            row[f"{suffix}_p90"] = group.quantile(0.9).item()

                        metrics.append(row)

            print(f"fold={fold}, {variant}: Dataset {seconds:.3f}s", flush=True)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    stats = pd.DataFrame(groups)
    stats.to_csv(output / "prototype_statistics.csv", index=False)
    pd.DataFrame(weights).to_csv(output / "huber_weights.csv", index=False)
    identifiers = [
        "fold",
        "corpus",
        "task",
        "modality",
        "label",
        "variant",
        "participants",
    ]
    huber = stats[stats.estimator.isin(("huber", "spherical_huber"))]
    huber[
        identifiers
        + [
            "scale",
            "delta",
            "scale_source",
            "min_weight",
            "max_weight",
            "mean_weight",
            "median_weight",
            "std_weight",
            "below_1",
            "below_05",
            "below_01",
            "effective_sample_size",
        ]
    ].to_csv(output / "huber_weight_statistics.csv", index=False)
    convergence = stats[
        identifiers
        + [
            "iterations",
            "lopo_max_iterations",
            "full_seconds",
            "lopo_seconds",
            "convergence",
        ]
    ]
    pd.concat((convergence, pd.DataFrame(failures)), ignore_index=True).to_csv(
        output / "estimator_convergence.csv", index=False
    )
    pd.DataFrame(timings).to_csv(output / "dataset_timings.csv", index=False)

    val = pd.DataFrame(metrics)
    keys = ["fold", "corpus", "task", "modality"]
    measurements = ["roc_auc", "average_precision"]
    for side in ("positive", "negative"):
        for statistic in ("mean", "std", "p10", "median", "p90"):
            measurements.append(f"{side}_{statistic}")

    mean = val.loc[val.variant.eq("mean"), keys + measurements]
    val = val.merge(mean, on=keys, suffixes=("", "_baseline"), validate="many_to_one")
    for name in measurements:
        val[f"{name}_delta"] = val[name] - val.pop(f"{name}_baseline")

    val.to_csv(output / "val_prototype_metrics.csv", index=False)
    val.loc[val.fold.isin((2, 3))].to_csv(
        output / "val_prototype_metrics_fold2_fold3.csv", index=False
    )
    improved = val.assign(
        roc_auc_improved=val.roc_auc_delta.gt(0),
        average_precision_improved=val.average_precision_delta.gt(0),
    )
    improved.groupby(["variant", "fold"], as_index=False).agg(
        cells=("roc_auc_improved", "size"),
        roc_auc_improved_share=("roc_auc_improved", "mean"),
        average_precision_improved_share=("average_precision_improved", "mean"),
    ).to_csv(output / "val_improvement_shares.csv", index=False)
    print(f"Saved TRAIN and VAL diagnostics to {output}")
    if failures:
        raise SystemExit(1)
