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
    TARGETS,
    canonical_samples,
    unavailable_artifacts,
)
from fusion.data.carewsm_fusion_dataset import CAREWSMFusionDataset
from fusion.data.carewsm_fusion_prototypes import CAREWSMFusionPrototypes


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

        if prototype_feature_keys is not None and not prototype_features:
            raise ValueError("prototype_feature_keys requires prototype_features: true")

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
        populations = {
            name: []
            for name in ("train", "val_care", "val_wsm", "test_care", "test_wsm")
        }
        excluded = Counter()
        unavailable = Counter()
        for corpus, root in (("CARE", Path(care_root)), ("WSM", Path(wsm_root))):
            for population, record in canonical_samples(root, corpus, fold):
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
        self.modalities = modalities
        prototypes = None
        if prototype_features:
            train_dataset = CAREWSMFusionDataset(populations["train"])
            prototypes = CAREWSMFusionPrototypes(
                train_dataset,
                prototype_modalities,
                scope=prototype_scope,
                feature_keys=prototype_feature_keys,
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
            )

        super().__init__(
            train_dataset=datasets["train"],
            val_dataset={
                name: datasets[name]
                for name in (
                    "val_care",
                    "val_wsm",
                    "test_care",
                    "test_wsm",
                )
            },
            test_dataset=None,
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
