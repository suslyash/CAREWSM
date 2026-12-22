"""Canonical CARE and WSM folds for saved modality features and logits."""

import csv
import gzip
from pathlib import Path
from typing import Any

from chimera_ml.core.registry import DATAMODULES
from chimera_ml.data.datamodule import DataModule

from common.carewsm_collate import carewsm_collate
from common.carewsm_split_metadata import parse_binary, read_rows
from fusion.data.carewsm_fusion_dataset import CAREWSMFusionDataset, TARGETS


class CAREWSMFusionDataModule(DataModule):
    """Build the audited cohort independently of which tensors the model uses."""

    def __init__(
        self,
        care_root: str,
        wsm_root: str,
        manifest: str,
        validity_manifest: str,
        fold: int,
        sources: dict[str, str],
        cohort_sources: list[str],
        batch_size: int = 32,
        num_workers: int = 0,
        shuffle_train: bool = True,
    ) -> None:
        if fold not in range(5):
            raise ValueError("fold must be in [0, 4]")

        if not sources or not sources.keys() <= {"audio", "video", "text"}:
            raise ValueError("Configure at least one audio, video, or text source")

        self.fold = fold
        roots = {"CARE": Path(care_root), "WSM": Path(wsm_root)}
        required_sources = set(cohort_sources)
        if not set(sources.values()) <= required_sources:
            raise ValueError(
                "All configured inputs must belong to the audited cohort sources"
            )

        with gzip.open(
            validity_manifest, mode="rt", newline="", encoding="utf-8"
        ) as handle:
            valid_sources = {
                (row["corpus"], row["sample_id"], row["source"])
                for row in csv.DictReader(handle)
                if int(row["fold"]) == fold and row["status"] == "valid"
            }

        target_rows = read_rows(Path(manifest))
        targets = {(row["corpus"], row["sample_id"]): row for row in target_rows}
        if len(targets) != len(target_rows):
            raise ValueError("Duplicate sample in the target manifest")

        populations = {
            name: []
            for name in ("train", "val_care", "val_wsm", "test_care", "test_wsm")
        }
        for corpus, root in roots.items():
            splits = root / "splits"
            source_paths = [splits / "videos.csv"]
            if corpus == "CARE":
                source_paths = [
                    splits / f"{part}.csv" for part in ("train", "dev", "test")
                ]

            metadata = {
                row["sample_id"]: row
                for path in source_paths
                for row in read_rows(path)
            }
            split_paths = {
                "train": splits / "folds" / f"fold_{fold}_train.csv",
                f"val_{corpus.lower()}": splits / "folds" / f"fold_{fold}_val.csv",
                f"test_{corpus.lower()}": splits / "test.csv",
            }
            profile_partitions = {}
            for population, split_path in split_paths.items():
                seen = set()
                for row in read_rows(split_path):
                    sample_id = row["sample_id"]
                    if sample_id in seen:
                        raise ValueError(f"Duplicate fold sample {corpus}/{sample_id}")

                    seen.add(sample_id)
                    source = metadata[sample_id]
                    target = targets[(corpus, sample_id)]
                    for field in ("profile_id", "video_id", "label_id", "subgroup"):
                        if row.get(field) and row[field] != source[field]:
                            raise ValueError(
                                f"Fold metadata mismatch for {corpus}/{sample_id}: {field}"
                            )

                    if not all(
                        (corpus, sample_id, name) in valid_sources
                        for name in required_sources
                    ):
                        continue

                    profile_id = source["profile_id"]
                    video_id = source["video_id"]
                    if (
                        profile_partitions.setdefault(profile_id, population)
                        != population
                    ):
                        raise ValueError(
                            f"Profile overlap across canonical splits: {corpus}/{profile_id}"
                        )

                    if any(
                        target[field] != source[field]
                        for field in ("profile_id", "video_id")
                    ):
                        raise ValueError(
                            f"Target manifest identity mismatch for {corpus}/{sample_id}"
                        )

                    if corpus == "CARE":
                        labels = {task: parse_binary(target[task]) for task in TARGETS}
                        for task, label in labels.items():
                            if (target[f"{task}_observed"].lower() == "true") != (
                                label is not None
                            ):
                                raise ValueError(
                                    f"Target mask mismatch for {corpus}/{sample_id}: {task}"
                                )

                        provenance = "CARE feature-audit target manifest"
                    else:
                        labels = {
                            task: parse_binary(source[f"y_{task}"]) for task in TARGETS
                        }
                        provenance = "WSM videos.csv y_* columns"

                    directory = (
                        root
                        / "extracted_unimodal"
                        / source["label_id"]
                        / source["subgroup"]
                        / f"PROFILE_{profile_id.removeprefix('PROFILE_')}"
                        / f"VIDEO_{video_id.removeprefix('VIDEO_')}"
                    )
                    artifacts = {
                        name: directory / f"{name}_fold{fold}.pickle"
                        for name in required_sources
                    }
                    for path in artifacts.values():
                        if not path.is_file():
                            raise FileNotFoundError(
                                f"Audited feature artifact disappeared: {path}"
                            )

                    populations[population].append(
                        {
                            "corpus": corpus,
                            "sample_id": sample_id,
                            "profile_id": profile_id,
                            "video_id": video_id,
                            "label_id": source["label_id"],
                            "subgroup": source["subgroup"],
                            "targets": labels,
                            "target_provenance": provenance,
                            "artifact_paths": {
                                modality: artifacts[name]
                                for modality, name in sources.items()
                            },
                        }
                    )

        self.populations = populations
        self.sources = sources
        datasets = {
            name: CAREWSMFusionDataset(records, sources)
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
        """Expose the selected fold, source identities, and population sizes."""
        context.set("data.module", self)
        context.set("data.fold", self.fold)
        context.set("data.sources", self.sources)
        context.set(
            "data.provenance_status", "Unknown upstream fit and selection provenance"
        )
        for name, records in self.populations.items():
            context.set(f"data.{name}_count", len(records))


@DATAMODULES.register("carewsm_fusion_datamodule")
def carewsm_fusion_datamodule(
    context: Any | None = None, **params: Any
) -> CAREWSMFusionDataModule:
    """Build canonical fold loaders for the configured saved modality sources."""
    return CAREWSMFusionDataModule(**params)
