"""Independently mean-pool each native audio feature family."""

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from common.carewsm_split_metadata import read_rows


class CAREWSMAudioDataset(Dataset[dict[str, Any]]):
    """Load native features and concatenate the means in configured order."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        feature_families: list[str],
        feature_specs: dict[str, dict[str, Any]],
    ) -> None:
        self.records = records
        self.feature_families = feature_families
        self.feature_specs = feature_specs

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        components = []
        for family in self.feature_families:
            path = record["feature_paths"][family]
            specification = self.feature_specs[family]
            if not path.exists():
                raise ValueError(f"feature artifact does not exist: {path}")

            if specification.get("format") == "csv":
                rows = read_rows(path)
                if not rows:
                    raise ValueError(f"feature artifact is empty: {path}")

                metadata_columns = set(specification.get("metadata", []))
                feature_columns = [
                    column for column in rows[0] if column not in metadata_columns
                ]
                if not feature_columns:
                    raise ValueError(f"feature artifact has no numeric columns: {path}")

                try:
                    values = np.asarray(
                        [
                            [float(row[column]) for column in feature_columns]
                            for row in rows
                        ],
                        dtype=np.float32,
                    )
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"invalid CSV feature schema: {path}") from exc
            else:
                with np.load(path, allow_pickle=False) as archive:
                    key = (
                        "embed"
                        if family == "emotionmsp_embeds"
                        else specification["embedding_keys"][0]
                    )
                    values = np.asarray(archive[key], dtype=np.float32)

            if values.ndim == 1:
                values = values.reshape(1, -1)

            if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
                raise ValueError(f"feature must be a non-empty 2-D array: {path}")

            if not np.isfinite(values).all():
                raise ValueError(f"feature contains non-finite values: {path}")

            components.append(values.mean(axis=0, keepdims=True))

        features = torch.from_numpy(np.concatenate(components, axis=1))
        labels = [record["targets"]["depression"], record["targets"]["parkinson"]]
        observed = torch.tensor(
            [label is not None for label in labels], dtype=torch.bool
        )
        targets = torch.tensor(
            [0.0 if label is None else label for label in labels], dtype=torch.float32
        )
        metadata = {
            name: record[name]
            for name in (
                "corpus",
                "sample_id",
                "profile_id",
                "video_id",
                "label_id",
                "subgroup",
            )
        }
        metadata["observed_targets"] = observed
        return {
            "inputs": {"audio_features": features},
            "targets": targets,
            "meta": metadata,
        }
