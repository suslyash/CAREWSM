"""Prototype residual fusion with learnable positive anchor scales."""

from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from torch import nn

from common.carewsm_split_metadata import CORPORA, TARGETS
from fusion.models.carewsm_prototype_residual_fusion_model import (
    CAREWSMPrototypeResidualFusionModel,
)


class CAREWSMAffinePrototypeResidualFusionModel(CAREWSMPrototypeResidualFusionModel):
    """Scale each anchor logit before adding its existing linear correction."""

    def __init__(self, anchor_modality: str, prototype_modalities: list[str]) -> None:
        super().__init__(anchor_modality, prototype_modalities)
        self.log_anchor_scale = nn.Parameter(torch.zeros(len(CORPORA), len(TARGETS)))

    def forward(self, batch: Batch) -> ModelOutput:
        """Apply positive corpus-task scales and return the full logit correction."""
        residual_output = super().forward(batch)
        assert residual_output.aux is not None
        base_logits = residual_output.aux["base_logits"]
        anchor_scale = self.log_anchor_scale.exp()[batch.inputs["corpus_id"]]
        preds = anchor_scale * base_logits + residual_output.aux["delta"]
        return ModelOutput(
            preds=preds,
            aux={
                "base_logits": base_logits,
                "delta": preds - base_logits,
                "anchor_scale": anchor_scale,
            },
        )


@MODELS.register("carewsm_affine_prototype_residual_fusion_model")
def carewsm_affine_prototype_residual_fusion_model(
    context: Any | None = None, **params: Any
) -> CAREWSMAffinePrototypeResidualFusionModel:
    """Build the configured affine prototype residual model."""
    return CAREWSMAffinePrototypeResidualFusionModel(**params)
