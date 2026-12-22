"""Canonical CARE and WSM folds for independently pooled audio features."""

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from chimera_ml.core.registry import DATAMODULES
from chimera_ml.data.datamodule import DataModule

from audio.data.carewsm_audio_dataset import CAREWSMAudioDataset
from common.carewsm_collate import carewsm_collate
from common.carewsm_split_metadata import canonical_samples, unavailable_artifacts


class CAREWSMAudioDataModule(DataModule):
    """Select recordings using only the configured native features."""

    def __init__(
        self,
        care_root: str,
        wsm_root: str,
        registry: str,
        feature_families: list[str],
        fold: int,
        batch_size: int = 32,
        num_workers: int = 0,
        shuffle_train: bool = True,
    ) -> None:
        if fold not in range(5):
            raise ValueError("fold must be in [0, 4]")

        if not feature_families or len(set(feature_families)) != len(feature_families):
            raise ValueError(
                "Configure a nonempty ordered list of distinct audio feature families"
            )

        self.fold = fold
        self.feature_families = feature_families
        specs = json.loads(Path(registry).read_text(encoding="utf-8"))["sources"]
        if any(
            family not in specs or specs[family]["modality"] != "audio"
            for family in feature_families
        ):
            raise ValueError(
                "All configured feature families must be present in the audio registry"
            )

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
                    / "extracted"
                    / record["label_id"]
                    / record["subgroup"]
                    / f"PROFILE_{profile}"
                    / f"VIDEO_{video}"
                )
                paths = {
                    family: directory / specs[family]["file"]
                    for family in feature_families
                }
                missing = unavailable_artifacts(paths)
                if missing:
                    excluded[(corpus, population)] += 1
                    unavailable.update((corpus, population, name) for name in missing)
                    continue

                record["feature_paths"] = paths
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
        datasets = {
            name: CAREWSMAudioDataset(records, feature_families, specs)
            for name, records in populations.items()
        }
        super().__init__(
            train_dataset=datasets["train"],
            val_dataset={name: datasets[name] for name in ("val_care", "val_wsm")},
            test_dataset={name: datasets[name] for name in ("test_care", "test_wsm")},
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=False,
            shuffle_train=shuffle_train,
            collate_fn=carewsm_collate,
        )

    def describe_context(self, context: Any) -> None:
        """Expose fold, feature selection, and population sizes."""
        context.set("data.module", self)
        context.set("data.fold", self.fold)
        context.set("data.feature_families", self.feature_families)
        context.set("data.pooling", "independent_mean")
        for name, records in self.populations.items():
            context.set(f"data.{name}_count", len(records))


@DATAMODULES.register("carewsm_audio_datamodule")
def carewsm_audio_datamodule(
    context: Any | None = None, **params: Any
) -> CAREWSMAudioDataModule:
    """Build the native audio fold loaders."""
    return CAREWSMAudioDataModule(**params)
