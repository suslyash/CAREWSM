"""Load and independently mean-pool native audio features."""

import logging
from collections import Counter
from typing import Any
from zipfile import BadZipFile

import numpy as np
import torch
from torch.utils.data import Dataset

from common.carewsm_split_metadata import read_rows


class CAREWSMAudioDataset(Dataset[dict[str, Any]]):
    """Preload valid audio features and recording metadata."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        feature_families: list[str],
        feature_specs: dict[str, dict[str, Any]],
    ) -> None:
        self.records: list[dict[str, Any]] = []
        self.samples: list[dict[str, Any]] = []

        logger = logging.getLogger(__name__)
        excluded = Counter()
        invalid = Counter()

        for record in records:
            components = []

            for family in feature_families:
                path = record["feature_paths"][family]
                specification = feature_specs[family]

                try:
                    if not path.is_file():
                        raise ValueError(f"Feature artifact does not exist: {path}")

                    if specification["format"] == "csv":
                        rows = read_rows(path)

                        if not rows:
                            raise ValueError(f"Empty CSV artifact: {path}")

                        metadata_columns = set(
                            specification.get("metadata", [])
                        )
                        feature_columns = [
                            column for column in rows[0]
                            if column not in metadata_columns
                        ]

                        if not feature_columns:
                            raise ValueError(f"No numeric columns: {path}")

                        values = np.asarray(
                            [
                                [float(row[column]) for column in feature_columns]
                                for row in rows
                            ],
                            dtype=np.float32,
                        )

                    elif specification["format"] == "npz":
                        with np.load(path, allow_pickle=False) as archive:
                            key = (
                                "embed"
                                if family == "emotionmsp_embeds"
                                else specification["embedding_keys"][0]
                            )
                            values = np.asarray(
                                archive[key],
                                dtype=np.float32,
                            )

                    else:
                        raise ValueError(
                            f"Unsupported feature format: {specification['format']}"
                        )

                    if values.ndim == 1:
                        values = values.reshape(1, -1)

                    if (
                        values.ndim != 2
                        or values.shape[0] == 0
                        or values.shape[1] == 0
                    ):
                        raise ValueError(
                            f"Expected a non-empty 2-D feature array: {path}"
                        )

                    if not np.isfinite(values).all():
                        raise ValueError(f"Non-finite feature values: {path}")

                    pooled = values.mean(axis=0, keepdims=True)

                    if not np.isfinite(pooled).all():
                        raise ValueError(f"Non-finite pooled features: {path}")

                    components.append(pooled)

                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    OSError,
                    EOFError,
                    BadZipFile,
                ) as exc:
                    excluded[record["corpus"]] += 1
                    invalid[(record["corpus"], family)] += 1
                    logger.debug("Invalid artifact %s: %s", path, exc)
                    break

            if len(components) != len(feature_families):
                continue

            features = torch.from_numpy(
                np.concatenate(components, axis=1)
            )

            labels = [
                record["targets"]["depression"],
                record["targets"]["parkinson"],
            ]
            observed = torch.tensor(
                [label is not None for label in labels],
                dtype=torch.bool,
            )
            targets = torch.tensor(
                [0.0 if label is None else label for label in labels],
                dtype=torch.float32,
            )

            metadata = {
                name: record[name]
                for name in (
                    "corpus",
                    "profile_id",
                    "video_id",
                    "label_id",
                    "subgroup",
                )
            }
            metadata["observed_targets"] = observed

            self.records.append(record)
            self.samples.append(
                {
                    "inputs": {"audio_features": features},
                    "targets": targets,
                    "meta": metadata,
                }
            )

        for corpus, count in excluded.items():
            invalid_counts = {
                family: total
                for (dataset, family), total in invalid.items()
                if dataset == corpus
            }

            logger.warning(
                "%s excluded %d recordings with invalid features: %s",
                corpus,
                count,
                invalid_counts,
            )

        logger.info(
            "Loaded %d of %d recordings",
            len(self.samples),
            len(records),
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.samples[index]