"""Chimera collation with the project target and temporal masks."""

from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.data.masking_collate import MaskingCollate


def carewsm_collate(samples: list[dict[str, Any]]) -> Batch:
    """Pad feature sequences and expose observed label and valid frame masks."""
    batch = MaskingCollate()(samples)
    observed = torch.stack([sample["meta"]["observed_targets"] for sample in samples])
    batch.masks["observed_targets"] = observed
    batch.masks["target_mask"] = observed

    sequence_lengths = torch.zeros(len(samples), dtype=torch.long)
    for name, features in batch.inputs.items():
        if features.ndim == 3:
            lengths = torch.tensor(
                [sample["inputs"][name].shape[0] for sample in samples]
            )
            sequence_lengths = torch.maximum(sequence_lengths, lengths)
            valid = torch.arange(features.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
            batch.masks[f"{name}_valid_mask"] = valid
            batch.masks[f"{name}_padding_mask"] = ~valid
            batch.masks[f"{name}_lengths"] = lengths

    batch.masks["sequence_mask"] = torch.arange(int(sequence_lengths.max())).unsqueeze(
        0
    ) < sequence_lengths.unsqueeze(1)
    return batch
