"""Canonical CARE and WSM folds for independently pooled audio features."""

import json
import logging
from pathlib import Path
from typing import Any

from chimera_ml.core.registry import DATAMODULES
from chimera_ml.data.datamodule import DataModule
from chimera_ml.training.builders import BuildContext

from audio.data.carewsm_audio_dataset import CAREWSMAudioDataset
from common.carewsm_collate import carewsm_collate
from common.carewsm_split_metadata import canonical_samples


class CAREWSMAudioDataModule(DataModule):
    """Build canonical audio fold datasets."""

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
        split_train_by_corpus: bool = False,
    ) -> None:
        if fold not in range(5):
            raise ValueError("Fold must be in [0, 4]")

        if not feature_families or len(set(feature_families)) != len(feature_families):
            raise ValueError(
                "Configure a nonempty ordered list of distinct audio feature families"
            )

        self.fold = fold
        self.care_root = Path(care_root)
        self.wsm_root = Path(wsm_root)
        self.feature_families = feature_families

        specs = json.loads(
            Path(registry).read_text(encoding="utf-8")
        )["sources"]

        for family in feature_families:
            if family not in specs or specs[family]["modality"] != "audio":
                raise ValueError(f"Unknown audio feature family: {family}")

            if specs[family]["format"] not in ("csv", "npz"):
                raise ValueError(f"Unsupported feature format for {family}")

            if (
                specs[family]["format"] == "npz"
                and family != "emotionmsp_embeds"
                and not specs[family].get("embedding_keys")
            ):
                raise ValueError(f"Missing embedding keys for {family}")

        populations = {
            name: []
            for name in (
                "train",
                "val_care",
                "val_wsm",
                "test_care",
                "test_wsm",
            )
        }

        for corpus, root in (
            ("CARE", self.care_root),
            ("WSM", self.wsm_root),
        ):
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

                record["feature_paths"] = {
                    family: directory / specs[family]["file"]
                    for family in feature_families
                }
                populations[population].append(record)

        if split_train_by_corpus:
            train_records = populations.pop("train")

            populations["train_care"] = [
                record for record in train_records
                if record["corpus"] == "CARE"
            ]
            populations["train_wsm"] = [
                record for record in train_records
                if record["corpus"] == "WSM"
            ]

        logger = logging.getLogger(__name__)
        datasets = {}

        for name, records in populations.items():
            records.sort(
                key=lambda record: (
                    record["corpus"],
                    record["sample_id"],
                )
            )

            logger.info(
                "Loading %s dataset for fold %d",
                name,
                fold,
            )

            dataset = CAREWSMAudioDataset(
                records=records,
                feature_families=feature_families,
                feature_specs=specs,
            )

            if len(dataset) == 0:
                raise ValueError(
                    f"No valid recordings in {name} for fold {fold}"
                )

            datasets[name] = dataset

        self.populations = {
            name: dataset.records
            for name, dataset in datasets.items()
        }

        if split_train_by_corpus:
            train_dataset = {
                "train_care": datasets["train_care"],
                "train_wsm": datasets["train_wsm"],
            }

            self.populations["train"] = (
                self.populations["train_care"]
                + self.populations["train_wsm"]
            )
        else:
            train_dataset = datasets["train"]

        super().__init__(
            train_dataset=train_dataset,
            val_dataset={
                name: datasets[name]
                for name in (
                    "val_care",
                    "val_wsm",
                    "test_care",
                    "test_wsm",
                )
            },
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=False,
            shuffle_train=shuffle_train,
            collate_fn=carewsm_collate,
        )

    def describe_context(self, context: BuildContext) -> None:
        """Expose fold, feature selection, and population sizes."""
        context.set("data.module", self)
        context.set("data.fold", self.fold)
        context.set("data.feature_families", self.feature_families)
        context.set("data.pooling", "independent_mean")

        for name, records in self.populations.items():
            context.set(f"data.{name}_count", len(records))


@DATAMODULES.register("carewsm_audio_datamodule")
def carewsm_audio_datamodule(
    context: BuildContext | None = None,
    **params: Any,
) -> CAREWSMAudioDataModule:
    """Build the native audio fold loaders."""
    return CAREWSMAudioDataModule(**params)