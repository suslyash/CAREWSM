"""Direct Dataset for audited CAREWSM audio, video, and text artifacts."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

MODALITIES = ("audio", "video", "text")
TARGETS = ("depression", "parkinson")


def load_pickle_array(path: Path, key: str) -> np.ndarray:
    """Load one representation array and reject invalid or supervised outputs."""
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if key not in payload:
        raise ValueError(f"missing representation key {key!r}: {path}")
    values = np.asarray(payload[key])
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f"representation must be non-empty [T,D]: {path}")
    if not np.issubdtype(values.dtype, np.floating):
        raise ValueError(f"representation must have a floating dtype: {path}")
    if not np.isfinite(values).all():
        raise ValueError(f"representation contains NaN/Inf: {path}")
    return values


def load_pickle_logits(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    values = np.asarray(payload["logits"], dtype=np.float32)
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError(f"logits must be finite [2]: {path}")
    return values[None, :]


class CAREWSMTrimodalDataset(Dataset[dict[str, Any]]):
    """Load exactly one explicitly selected source for each modality."""

    def __init__(
        self,
        records,
        sources,
        video_source=None,
        text_source=None,
        representation_key="shared_features",
        extra_representation_keys=None,
        extra_logit_modalities=None,
        representation_keys=None,
    ):
        self.records = tuple(records)
        if isinstance(sources, dict):
            self.sources = dict(sources)
        else:
            self.sources = {
                "audio": sources,
                "video": video_source,
                "text": text_source,
            }
        self.sources = {
            modality: source
            for modality, source in self.sources.items()
            if source is not None
        }
        self.modalities = tuple(self.sources)
        self.representation_key = representation_key
        self.representation_keys = {
            modality: tuple(keys)
            for modality, keys in (representation_keys or {}).items()
        }
        self.extra_logit_modalities = tuple(extra_logit_modalities or ())
        self.extra_representation_keys = {
            modality: tuple(keys)
            for modality, keys in (extra_representation_keys or {}).items()
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        inputs, lengths, paths = {}, {}, {}
        for modality in self.modalities:
            path = Path(record["artifact_paths"][modality])
            keys = self.representation_keys.get(modality, (self.representation_key,))
            for key in keys:
                extra = load_pickle_array(path, key)
                name = (
                    modality if key == self.representation_key else f"{modality}_{key}"
                )
                inputs[name] = torch.from_numpy(extra)
                lengths[name] = int(extra.shape[0])
                paths[name] = str(path)
            for key in self.extra_representation_keys.get(modality, ()):
                if key in keys:
                    continue
                extra = load_pickle_array(path, key)
                inputs[f"{modality}_{key}"] = torch.from_numpy(extra)
                lengths[f"{modality}_{key}"] = int(extra.shape[0])
                paths[f"{modality}_{key}"] = str(path)
            if modality in self.extra_logit_modalities:
                logits = load_pickle_logits(path)
                inputs[f"{modality}_logits"] = torch.from_numpy(logits)
                lengths[f"{modality}_logits"] = 1
                paths[f"{modality}_logits"] = str(path)
        observed = torch.tensor(
            [record["targets"][target] is not None for target in TARGETS],
            dtype=torch.bool,
        )
        targets = torch.tensor(
            [
                record["targets"][target] if observed[idx] else float("nan")
                for idx, target in enumerate(TARGETS)
            ],
            dtype=torch.float32,
        )
        metadata = {
            "corpus": record["corpus"],
            "sample_id": record["sample_id"],
            "profile_id": record["profile_id"],
            "video_id": record["video_id"],
            "label_id": record["label_id"],
            "subgroup": record["subgroup"],
            "sources": dict(self.sources),
            "representation_key": self.representation_key,
            "artifact_paths": paths,
            "lengths": lengths,
            "target_provenance": record["target_provenance"],
            "provenance_status": "UNKNOWN / BLOCKED: upstream FIT/SELECTION",
            "observed_targets": observed,
            "masks": {
                "sequence_mask": torch.ones(
                    lengths[
                        next(
                            key for key in lengths if key.startswith(self.modalities[0])
                        )
                    ],
                    dtype=torch.bool,
                ),
                "target_mask": observed,
                "observed_targets": observed,
            },
        }
        return {"inputs": inputs, "targets": targets, "meta": metadata}


def trimodal_collate(batch: list[dict[str, Any]]) -> Any:
    """Use Chimera padding and add modality-specific lengths and valid masks."""
    from chimera_ml.core.batch import Batch
    from chimera_ml.data.masking_collate import MaskingCollate

    collated = MaskingCollate()(batch)
    modalities = tuple(batch[0]["inputs"])
    lengths = {
        modality: torch.tensor(
            [int(sample["inputs"][modality].shape[0]) for sample in batch],
            dtype=torch.long,
        )
        for modality in modalities
    }
    masks = dict(collated.masks or {})
    for modality, values in lengths.items():
        maximum = int(values.max().item())
        valid = torch.arange(maximum).unsqueeze(0) < values.unsqueeze(1)
        masks[f"{modality}_lengths"] = values
        masks[f"{modality}_valid_mask"] = valid
        masks[f"{modality}_padding_mask"] = ~valid
    masks["target_mask"] = torch.stack(
        [sample["meta"]["masks"]["target_mask"] for sample in batch]
    )
    masks["observed_targets"] = torch.stack(
        [sample["meta"]["masks"]["observed_targets"] for sample in batch]
    )
    return Batch(
        inputs=collated.inputs,
        targets=collated.targets,
        masks=masks,
        meta=collated.meta,
    )
