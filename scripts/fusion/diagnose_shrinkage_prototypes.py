"""Measure TRAIN shrinkage statistics and held-out VAL prototype discrimination."""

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
        "--output-dir",
        type=Path,
        default=Path("logs/fusion/shrinkage_prototype_analysis"),
    )
    args = parser.parse_args()
    load_entrypoint_plugins()
    logging.getLogger("fusion.data.carewsm_fusion_datamodule").setLevel(logging.ERROR)
    root = Path(__file__).resolve().parents[2] / "configs" / "fusion"
    groups = []
    metrics = []
    timings = []
    for fold in range(5):
        original = root / "participant_balanced_mtl" / f"{BASELINE}_fold{fold}.yaml"
        baseline = yaml.safe_load(original.read_text())["data"]
        # Lambda zero exposes the same local prototypes with diagnostic statistics.
        variants = {
            "corpus_only": baseline
            | {
                "params": baseline["params"]
                | {
                    "prototype_shrinkage": "fixed",
                    "prototype_shrinkage_lambda": 0.0,
                }
            }
        }
        directory = root / "shrinkage_prototype_residual"
        for path in sorted(directory.glob(f"*_independent_fold{fold}.yaml")):
            name = path.stem.removeprefix("llm_a2_g2_v4_shrinkage_").removesuffix(
                f"_independent_fold{fold}"
            )
            variants[name] = yaml.safe_load(path.read_text())["data"]

        if len(variants) != 7:
            raise ValueError(f"Expected seven prototype variants on fold {fold}")

        reference = build_datamodule(
            baseline | {"params": baseline["params"] | {"prototype_features": False}}
        )
        for variant, config in variants.items():
            start = perf_counter()
            data = build_datamodule(config)
            seconds = perf_counter() - start
            if data.populations != reference.populations:
                raise ValueError(
                    f"Population differs from baseline in {variant} fold {fold}"
                )

            timings.append(
                dict(
                    fold=fold,
                    variant=variant,
                    train_records=len(data.train_dataset),
                    dataset_seconds=seconds,
                )
            )
            diagnostics = data.train_dataset.prototypes.diagnostics
            groups.extend(row | dict(fold=fold, variant=variant) for row in diagnostics)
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
                        local_counts = [
                            row["local_participants"]
                            for row in diagnostics
                            if row["corpus"] == corpus
                            and row["task"] == task
                            and row["modality"] == modality
                        ]
                        metrics.append(
                            dict(
                                fold=fold,
                                variant=variant,
                                corpus=corpus,
                                task=task,
                                modality=modality,
                                min_local_class_participants=min(local_counts),
                                observed_records=labels.numel(),
                                roc_auc=roc_auc_score(labels, values),
                                average_precision=average_precision_score(
                                    labels, values
                                ),
                            )
                        )

            print(f"fold={fold} {variant}: Dataset {seconds:.3f}s", flush=True)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(groups)
    keys = ["fold", "corpus", "task", "label", "modality"]
    table.loc[
        table.variant.eq("corpus_only"),
        keys + ["local_participants", "global_participants"],
    ].to_csv(output / "participant_counts.csv", index=False)
    table[keys + ["variant", "coefficient", "lopo_coefficient"]].to_csv(
        output / "shrinkage_coefficients.csv", index=False
    )
    table[
        keys
        + [
            "variant",
            "local_norm",
            "global_norm",
            "cosine_local_global",
            "cosine_shrinkage_local",
            "cosine_shrinkage_global",
        ]
    ].to_csv(output / "prototype_similarity.csv", index=False)
    val = pd.DataFrame(metrics)
    measures = ["roc_auc", "average_precision"]
    keys = ["fold", "corpus", "task", "modality"]
    local = val.loc[val.variant.eq("corpus_only"), keys + measures]
    val = val.merge(
        local, on=keys, suffixes=("", "_corpus_only"), validate="many_to_one"
    )
    for measure in measures:
        val[f"{measure}_delta"] = val[measure] - val[f"{measure}_corpus_only"]

    val.to_csv(output / "val_prototype_metrics.csv", index=False)
    val.loc[val.fold.isin((2, 3))].to_csv(
        output / "val_prototype_metrics_fold2_fold3.csv", index=False
    )
    pd.DataFrame(timings).to_csv(output / "dataset_timings.csv", index=False)
    print(f"Saved TRAIN and VAL diagnostics to {output}")
