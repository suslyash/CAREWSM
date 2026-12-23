"""Canonical CARE and WSM folds for saved modality features and logits."""

import logging
from collections import Counter
from pathlib import Path
from typing import Any

from chimera_ml.core.registry import DATAMODULES
from chimera_ml.data.datamodule import DataModule

from common.carewsm_collate import carewsm_collate
from common.carewsm_split_metadata import canonical_samples, unavailable_artifacts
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
                train_dataset, prototype_modalities, scope=prototype_scope
            )

        datasets = {
            name: CAREWSMFusionDataset(
                records, prototypes, leave_one_participant_out=name == "train"
            )
            for name, records in populations.items()
        }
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
