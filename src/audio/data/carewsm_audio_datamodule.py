"""Canonical CARE and WSM folds for independently pooled audio features."""

import json
from pathlib import Path
from typing import Any

from chimera_ml.core.registry import DATAMODULES
from chimera_ml.data.datamodule import DataModule

from audio.data.carewsm_audio_dataset import CAREWSMAudioDataset
from common.carewsm_collate import carewsm_collate
from common.carewsm_split_metadata import parse_binary, read_rows


class CAREWSMAudioDataModule(DataModule):
    """Use one audited audio cohort with ordered, configuration-specific inputs."""

    def __init__(
        self,
        care_root: str,
        wsm_root: str,
        manifest: str,
        registry: str,
        feature_families: list[str],
        cohort_feature_families: list[str],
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
        roots = {"CARE": Path(care_root), "WSM": Path(wsm_root)}
        required = set(feature_families) | set(cohort_feature_families)
        specs = json.loads(Path(registry).read_text(encoding="utf-8"))["sources"]
        if any(
            family not in specs or specs[family]["modality"] != "audio"
            for family in required
        ):
            raise ValueError(
                "All configured feature families must be present in the audio registry"
            )

        manifest_rows = read_rows(Path(manifest))
        availability = {(row["corpus"], row["sample_id"]): row for row in manifest_rows}
        if len(availability) != len(manifest_rows):
            raise ValueError("Duplicate sample in the audio availability manifest")

        populations = {
            name: []
            for name in ("train", "val_care", "val_wsm", "test_care", "test_wsm")
        }
        for corpus, root in roots.items():
            splits = root / "splits"
            metadata = {}
            for part in ("dev", "train", "test"):
                for row in read_rows(splits / f"{part}.csv"):
                    metadata.setdefault(row["sample_id"], row)

            split_paths = {
                "train": splits / "folds" / f"fold_{fold}_train.csv",
                f"val_{corpus.lower()}": splits / "folds" / f"fold_{fold}_val.csv",
                f"test_{corpus.lower()}": splits / "test.csv",
            }
            profile_partitions = {}
            for population, path in split_paths.items():
                seen = set()
                for row in sorted(read_rows(path), key=lambda item: item["sample_id"]):
                    sample_id = row["sample_id"]
                    if sample_id in seen:
                        raise ValueError(f"Duplicate split sample {corpus}/{sample_id}")

                    seen.add(sample_id)
                    source = metadata[sample_id]
                    audited = availability[(corpus, sample_id)]
                    if not all(
                        audited[f"{family}_status"] == "VALID" for family in required
                    ):
                        continue

                    profile_id = source["profile_id"]
                    if row.get("profile_id") and row["profile_id"] != profile_id:
                        raise ValueError(
                            f"Fold profile mismatch for {corpus}/{sample_id}"
                        )

                    if (
                        profile_partitions.setdefault(profile_id, population)
                        != population
                    ):
                        raise ValueError(
                            f"Profile overlap across canonical splits: {corpus}/{profile_id}"
                        )

                    labels = {}
                    for task in ("depression", "parkinson"):
                        label = parse_binary(audited[task])
                        if (audited[f"{task}_observed"].lower() == "true") != (
                            label is not None
                        ):
                            raise ValueError(
                                f"Target mask mismatch for {corpus}/{sample_id}: {task}"
                            )

                        labels[task] = label

                    source_video_dir = Path(source.get("video_dir", ""))
                    video_id = source.get(
                        "video_id"
                    ) or source_video_dir.name.removeprefix("VIDEO_")
                    label_id = source.get("label_id", source.get("stratum", ""))
                    subgroup = source["subgroup"]
                    directory = (
                        root
                        / "extracted"
                        / label_id
                        / subgroup
                        / f"PROFILE_{profile_id.removeprefix('PROFILE_')}"
                        / f"VIDEO_{video_id.removeprefix('VIDEO_')}"
                    )
                    if not directory.exists():
                        if source_video_dir.parts and source_video_dir.parts[0] in (
                            root.name,
                            "CARE",
                            "WSM_NEW",
                        ):
                            source_video_dir = Path(*source_video_dir.parts[1:])

                        directory = root / source_video_dir

                    populations[population].append(
                        {
                            "corpus": corpus,
                            "sample_id": sample_id,
                            "profile_id": profile_id,
                            "video_id": video_id,
                            "label_id": label_id,
                            "subgroup": subgroup,
                            **labels,
                            "feature_paths": {
                                family: directory / specs[family]["file"]
                                for family in feature_families
                            },
                        }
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
