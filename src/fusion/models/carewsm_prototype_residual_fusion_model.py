"""Linear corpus-specific residual corrections to saved anchor logits."""

from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel
from torch import nn

from common.carewsm_split_metadata import CORPORA, TARGETS


class CAREWSMPrototypeResidualFusionModel(BaseModel):
    """Learn a linear logit correction for each corpus and disease."""

    def __init__(self, anchor_modality: str, prototype_modalities: list[str]) -> None:
        super().__init__()
        if not anchor_modality.isidentifier():
            raise ValueError("Invalid anchor modality identifier")

        if len(set(prototype_modalities)) != len(prototype_modalities) or any(
            not modality.isidentifier() for modality in prototype_modalities
        ):
            raise ValueError("Configure distinct prototype modality identifiers")

        self.anchor_modality = anchor_modality
        self.prototype_modalities = tuple(prototype_modalities)
        self.bias = nn.Parameter(torch.zeros(len(CORPORA), len(TARGETS)))
        self.prototype_weights: nn.Parameter | None = None
        if self.prototype_modalities:
            self.prototype_weights = nn.Parameter(
                torch.zeros(len(CORPORA), len(TARGETS), len(self.prototype_modalities))
            )

    def forward(self, batch: Batch) -> ModelOutput:
        """Add each recording's corpus-task correction to its anchor logits."""
        anchor_key = f"{self.anchor_modality}_logits"
        anchor_logits = batch.inputs.get(anchor_key)
        if (
            anchor_logits is None
            or anchor_logits.ndim != 2
            or anchor_logits.shape[1] != len(TARGETS)
        ):
            raise ValueError(f"Expected {anchor_key} [batch, {len(TARGETS)}]")

        base_logits = anchor_logits.float()
        corpus_ids = batch.inputs.get("corpus_id")
        if (
            corpus_ids is None
            or corpus_ids.shape != (base_logits.shape[0],)
            or corpus_ids.dtype != torch.long
        ):
            raise ValueError("Expected corpus_id [batch] as torch.long")

        if ((corpus_ids < 0) | (corpus_ids >= len(CORPORA))).any():
            raise ValueError("corpus_id must be 0 (CARE) or 1 (WSM)")

        correction = self.bias[corpus_ids]
        if self.prototype_weights is not None:
            modality_scores = []
            for modality in self.prototype_modalities:
                key = f"{modality}_prototype_scores"
                scores = batch.inputs.get(key)
                if scores is None or scores.shape != base_logits.shape:
                    raise ValueError(
                        f"Expected {key} with shape {tuple(base_logits.shape)}"
                    )

                modality_scores.append(scores.float())

            # Both tensors have shape [batch, task, modality].
            scores = torch.stack(modality_scores, dim=-1)
            weights = self.prototype_weights[corpus_ids]
            correction = correction + (scores * weights).sum(dim=-1)

        return ModelOutput(
            preds=base_logits + correction,
            aux={"base_logits": base_logits, "delta": correction},
        )


@MODELS.register("carewsm_prototype_residual_fusion_model")
def carewsm_prototype_residual_fusion_model(
    context: Any | None = None, **params: Any
) -> CAREWSMPrototypeResidualFusionModel:
    """Build the configured corpus-specific linear residual model."""
    return CAREWSMPrototypeResidualFusionModel(**params)
