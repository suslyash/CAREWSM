"""Dataset for saved CAREWSM modality features and logits."""

import pickle
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

TARGETS = ("depression", "parkinson")


class CAREWSMFusionDataset(Dataset[dict[str, Any]]):
    """Load both tensors from each explicitly configured modality source."""

    def __init__(self, records: list[dict[str, Any]], sources: dict[str, str]) -> None:
        self.records = records
        self.sources = sources

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        inputs = {}
        for modality, path in record["artifact_paths"].items():
            with path.open("rb") as handle:
                artifact = pickle.load(handle)

            features = np.asarray(artifact["shared_features"])
            logits = np.asarray(artifact["logits"], dtype=np.float32)
            if (
                features.ndim != 2
                or features.shape[0] == 0
                or features.shape[1] == 0
                or not np.issubdtype(features.dtype, np.floating)
                or not np.isfinite(features).all()
            ):
                raise ValueError(f"Expected finite shared features [T, D] in {path}")

            if logits.shape != (2,) or not np.isfinite(logits).all():
                raise ValueError(
                    f"Expected finite Depression/Parkinson logits [2] in {path}"
                )

            inputs[f"{modality}_features"] = torch.from_numpy(features)
            inputs[f"{modality}_logits"] = torch.from_numpy(logits)

        labels = [record["targets"][task] for task in TARGETS]
        observed = torch.tensor(
            [label is not None for label in labels], dtype=torch.bool
        )
        targets = torch.tensor(
            [float("nan") if label is None else label for label in labels],
            dtype=torch.float32,
        )
        metadata = {
            "corpus": record["corpus"],
            "sample_id": record["sample_id"],
            "profile_id": record["profile_id"],
            "video_id": record["video_id"],
            "label_id": record["label_id"],
            "subgroup": record["subgroup"],
            "sources": self.sources,
            "artifact_paths": {
                key: str(path) for key, path in record["artifact_paths"].items()
            },
            "target_provenance": record["target_provenance"],
            "provenance_status": "Unknown upstream fit and selection provenance",
            "observed_targets": observed,
        }
        return {"inputs": inputs, "targets": targets, "meta": metadata}
