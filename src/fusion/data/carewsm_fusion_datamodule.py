"""Canonical CARE and WSM folds for saved modality features and logits."""

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from chimera_ml.core.registry import DATAMODULES
from chimera_ml.data.datamodule import DataModule

from common.carewsm_collate import carewsm_collate
from common.carewsm_split_metadata import (
    CORPORA,
    TARGETS,
    canonical_samples,
    unavailable_artifacts,
)
from fusion.data.carewsm_fusion_dataset import CAREWSMFusionDataset
from fusion.data.carewsm_fusion_multi_prototypes import CAREWSMFusionMultiPrototypes
from fusion.data.carewsm_fusion_prototypes import CAREWSMFusionPrototypes
from fusion.data.carewsm_fusion_robust_prototypes import CAREWSMFusionRobustPrototypes
from fusion.data.carewsm_fusion_shrinkage_prototypes import (
    CAREWSMFusionShrinkagePrototypes,
)


class CAREWSMFusionDataModule(DataModule):
    """Select recordings using only the configured saved modality sources."""

    def __init__(
        self,
        care_root: str,
        wsm_root: str,
        fold: int,
        modalities: list[str],
        batch_size: int = 32,
        num_workers: int = 0,
        shuffle_train: bool = True,
        prototype_features: bool = False,
        prototype_scope: str = "global",
        prototype_modalities: list[str] | None = None,
        participant_balancing: bool = False,
        prototype_feature_keys: dict[str, dict[str, str]] | None = None,
        num_prototypes: int | None = None,
        prototype_reduction: str = "max",
        prototype_temperature: float = 0.1,
        prototype_shrinkage: str | None = None,
        prototype_shrinkage_lambda: float | None = None,
        prototype_shrinkage_tau: float | None = None,
        prototype_estimator: str | None = None,
        prototype_trim_fraction: float | None = None,
        prototype_huber_multiplier: float | None = None,
        source_corpus: str | None = None,
        test_only: bool = False,
        evaluation_only: bool = False,
        all_corpus_prototypes: bool = False,
    ) -> None:
        if fold not in range(5):
            raise ValueError("fold must be in [0, 4]")

        if not modalities or len(set(modalities)) != len(modalities):
            raise ValueError(
                "Configure a nonempty list of distinct artifact source identifiers"
            )

        if any(not source.isidentifier() for source in modalities):
            raise ValueError("Invalid artifact source identifier")

        if prototype_scope not in ("global", "corpus"):
            raise ValueError("prototype_scope must be 'global' or 'corpus'")

        if source_corpus is not None and (
            source_corpus not in CORPORA
            or not prototype_features
            or prototype_shrinkage is None
        ):
            raise ValueError(
                "source_corpus requires CARE or WSM with shrinkage prototypes"
            )

        if source_corpus is not None and test_only:
            raise ValueError("test_only requires the original joint TRAIN populations")

        if all_corpus_prototypes and (
            not evaluation_only
            or source_corpus is not None
            or prototype_shrinkage is None
        ):
            raise ValueError(
                "all_corpus_prototypes requires evaluation_only and joint TRAIN shrinkage"
            )

        if prototype_feature_keys is not None and not prototype_features:
            raise ValueError("prototype_feature_keys requires prototype_features: true")

        if prototype_estimator is None and (
            prototype_trim_fraction is not None
            or prototype_huber_multiplier is not None
        ):
            raise ValueError("Robust estimator settings require prototype_estimator")

        if prototype_estimator is not None and (
            not prototype_features
            or prototype_scope != "corpus"
            or prototype_feature_keys is not None
            or num_prototypes is not None
            or prototype_shrinkage is not None
        ):
            raise ValueError(
                "Robust estimation requires corpus-scoped shared single prototypes"
            )

        if prototype_shrinkage is None and (
            prototype_shrinkage_lambda is not None
            or prototype_shrinkage_tau is not None
        ):
            raise ValueError("Shrinkage coefficients require prototype_shrinkage")

        if prototype_shrinkage is not None and (
            not prototype_features
            or prototype_scope != "corpus"
            or prototype_feature_keys is not None
            or num_prototypes is not None
        ):
            raise ValueError(
                "Shrinkage requires corpus-scoped shared single prototypes"
            )

        if num_prototypes is None and (
            prototype_reduction != "max" or prototype_temperature != 0.1
        ):
            raise ValueError(
                "Prototype reduction and temperature require num_prototypes"
            )

        if num_prototypes is not None and (
            not prototype_features
            or prototype_scope != "corpus"
            or prototype_feature_keys is not None
        ):
            raise ValueError(
                "Multi-prototype fitting requires corpus-scoped shared prototype features"
            )

        if prototype_modalities is None:
            prototype_modalities = modalities
        elif (
            not prototype_modalities
            or len(set(prototype_modalities)) != len(prototype_modalities)
            or not set(prototype_modalities).issubset(modalities)
        ):
            raise ValueError(
                "prototype_modalities must be a nonempty subset of modalities"
            )

        self.fold = fold
        self.source_corpus = source_corpus
        self.test_only = test_only
        self.evaluation_only = evaluation_only
        evaluation_splits = ("val_care", "val_wsm", "test_care", "test_wsm")
        if source_corpus is not None:
            (target_corpus,) = (corpus for corpus in CORPORA if corpus != source_corpus)
            evaluation_splits = (
                f"val_{source_corpus.lower()}",
                f"test_{target_corpus.lower()}",
            )
        elif test_only:
            evaluation_splits = ("test_care", "test_wsm")

        populations = {name: [] for name in ("train", *evaluation_splits)}
        excluded = Counter()
        unavailable = Counter()
        for corpus, root in (("CARE", Path(care_root)), ("WSM", Path(wsm_root))):
            for population, record in canonical_samples(root, corpus, fold):
                if population not in populations or (
                    population == "train"
                    and source_corpus is not None
                    and corpus != source_corpus
                ):
                    continue

                profile = record["profile_id"].removeprefix("PROFILE_")
                video = record["video_id"].removeprefix("VIDEO_")
                directory = (
                    root
                    / "extracted_unimodal"
                    / record["label_id"]
                    / record["subgroup"]
                    / f"PROFILE_{profile}"
                    / f"VIDEO_{video}"
                )
                paths = {
                    source: directory / f"{source}_fold{fold}.pickle"
                    for source in modalities
                }
                missing = unavailable_artifacts(paths)
                if missing:
                    excluded[(corpus, population)] += 1
                    unavailable.update((corpus, population, name) for name in missing)
                    continue

                record["artifact_paths"] = paths
                populations[population].append(record)

        logger = logging.getLogger(__name__)
        for (corpus, population), count in excluded.items():
            missing_counts = {
                name: total
                for (dataset, split, name), total in unavailable.items()
                if dataset == corpus and split == population
            }
            logger.warning(
                "%s %s fold %d excluded %d samples with missing or empty artifacts: %s",
                corpus,
                population,
                fold,
                count,
                missing_counts,
            )

        self.populations = populations
        if source_corpus is not None or test_only or evaluation_only:
            for name, records in populations.items():
                if not records:
                    raise ValueError(f"No eligible {name} recordings in fold {fold}")

        self.modalities = modalities
        prototypes = None
        if prototype_features:
            train_dataset = CAREWSMFusionDataset(populations["train"])
            if prototype_estimator is not None:
                prototypes = CAREWSMFusionRobustPrototypes(
                    train_dataset,
                    prototype_modalities,
                    prototype_estimator,
                    trim_fraction=prototype_trim_fraction,
                    huber_multiplier=prototype_huber_multiplier,
                )
            elif prototype_shrinkage is not None:
                prototypes = CAREWSMFusionShrinkagePrototypes(
                    train_dataset,
                    prototype_modalities,
                    prototype_shrinkage,
                    fixed_lambda=prototype_shrinkage_lambda,
                    tau=prototype_shrinkage_tau,
                    corpora=CORPORA if source_corpus is None else (source_corpus,),
                )
            elif num_prototypes is None:
                prototypes = CAREWSMFusionPrototypes(
                    train_dataset,
                    prototype_modalities,
                    scope=prototype_scope,
                    feature_keys=prototype_feature_keys,
                )
            else:
                prototypes = CAREWSMFusionMultiPrototypes(
                    train_dataset,
                    prototype_modalities,
                    num_prototypes,
                    reduction=prototype_reduction,
                    temperature=prototype_temperature,
                )

        self.participant_class_counts: (
            dict[tuple[str, str], dict[str, Counter[float]]] | None
        ) = None
        train_weights = None
        if participant_balancing:
            train_records = populations["train"]
            counts: dict[tuple[str, str], dict[str, Counter[float]]] = {}
            for record in train_records:
                for task in TARGETS:
                    label = record["targets"][task]
                    if label is None:
                        continue

                    participants = counts.setdefault((record["corpus"], task), {})
                    participant_labels = participants.setdefault(
                        record["participant_id"], Counter()
                    )
                    participant_labels[label] += 1

            participant_group_means: dict[tuple[str, str], float] = {}
            for group, participants in counts.items():
                observed = sum(labels.total() for labels in participants.values())
                participant_group_means[group] = observed / len(participants)

            self.participant_class_counts = counts
            # Missing labels are excluded by the existing observed-target mask.
            train_weights = torch.ones(
                (len(train_records), len(TARGETS)), dtype=torch.float64
            )
            for index, record in enumerate(train_records):
                for task_index, task in enumerate(TARGETS):
                    if record["targets"][task] is None:
                        continue

                    group = (record["corpus"], task)
                    count = counts[group][record["participant_id"]].total()
                    train_weights[index, task_index] = (
                        participant_group_means[group] / count
                    )

        datasets = {}
        for name, records in populations.items():
            if name == "train" and evaluation_only:
                continue

            weights = None
            if train_weights is not None:
                if name == "train":
                    weights = train_weights
                else:
                    # Evaluation keeps the TRAIN group and class weights only.
                    weights = torch.ones(
                        (len(records), len(TARGETS)), dtype=torch.float64
                    )

            datasets[name] = CAREWSMFusionDataset(
                records,
                prototypes,
                leave_one_participant_out=name == "train",
                participant_weights=weights,
                source_corpus=source_corpus,
                all_corpus_prototypes=all_corpus_prototypes,
            )

        evaluation_datasets = {name: datasets[name] for name in evaluation_splits}
        validation_datasets = None if test_only else evaluation_datasets
        test_datasets = evaluation_datasets if test_only else None
        if evaluation_only and not test_only:
            validation_datasets = {
                name: dataset
                for name, dataset in evaluation_datasets.items()
                if name.startswith("val_")
            }
            test_datasets = {
                name: dataset
                for name, dataset in evaluation_datasets.items()
                if name.startswith("test_")
            }

        super().__init__(
            train_dataset=None if test_only or evaluation_only else datasets["train"],
            val_dataset=validation_datasets,
            test_dataset=test_datasets,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=False,
            shuffle_train=shuffle_train,
            collate_fn=carewsm_collate,
        )

    def describe_context(self, context: Any) -> None:
        """Expose the selected fold, source identities, and population sizes."""
        context.set("data.module", self)
        context.set("data.fold", self.fold)
        context.set("data.modalities", self.modalities)
        for name, records in self.populations.items():
            context.set(f"data.{name}_count", len(records))


@DATAMODULES.register("carewsm_fusion_datamodule")
def carewsm_fusion_datamodule(
    context: Any | None = None, **params: Any
) -> CAREWSMFusionDataModule:
    """Build canonical fold loaders for the configured saved modality sources."""
    return CAREWSMFusionDataModule(**params)
