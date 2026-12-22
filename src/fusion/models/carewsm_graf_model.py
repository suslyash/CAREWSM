"""Gated residual attention over saved modality features and anchor logits."""

from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel
from torch import nn


class CAREWSMGatedResidualAttentionFusionModel(BaseModel):
    """Use one query per disease to correct a configured modality's logits."""

    def __init__(
        self,
        feature_dimensions: dict[str, int],
        anchor_modality: str,
    ) -> None:
        super().__init__()
        if not feature_dimensions:
            raise ValueError("Configure at least one attention source")

        self.anchor_modality = anchor_modality
        self.projections = nn.ModuleDict(
            {
                modality: nn.Sequential(
                    nn.LayerNorm(dimension), nn.Linear(dimension, 64), nn.GELU()
                )
                for modality, dimension in feature_dimensions.items()
            }
        )
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.queries = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, 64)) for _ in range(2)]
        )
        self.norm = nn.LayerNorm(64)
        self.delta_heads = nn.ModuleList([nn.Linear(64, 1) for _ in range(2)])
        self.gates = nn.ModuleList([nn.Linear(64, 1) for _ in range(2)])
        for head in self.delta_heads + self.gates:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, batch: Batch) -> ModelOutput:
        # GRAF is defined over one pooled token per configured source.  Reject
        # temporal input explicitly instead of silently dropping frames.
        for source in self.projections:
            features = batch.inputs[f"{source}_features"]
            if features.ndim != 3 or features.shape[1] != 1:
                raise ValueError(
                    f"GRAF requires singleton {source}_features [batch, 1, channels]"
                )

        tokens = torch.stack(
            [
                projection(batch.inputs[f"{source}_features"][:, 0].float())
                for source, projection in self.projections.items()
            ],
            dim=1,
        )
        deltas = []
        gates = []
        for task, query in enumerate(self.queries):
            expanded_query = query.unsqueeze(0).expand(tokens.shape[0], -1, -1)
            attended, _ = self.attention(expanded_query, tokens, tokens)
            context = self.norm(attended[:, 0])
            deltas.append(self.delta_heads[task](context))
            gates.append(torch.sigmoid(self.gates[task](context)))

        raw_delta = torch.cat(deltas, dim=1)
        gate = torch.cat(gates, dim=1)
        correction = raw_delta * gate
        base_logits = batch.inputs[f"{self.anchor_modality}_logits"].float()
        return ModelOutput(
            preds=base_logits + correction,
            aux={
                "base_logits": base_logits,
                "delta": raw_delta,
                "gate": gate,
            },
        )


@MODELS.register("carewsm_graf_model")
def carewsm_graf_model(
    context: Any | None = None, **params: Any
) -> CAREWSMGatedResidualAttentionFusionModel:
    """Build the GRAF model from its configured features and anchor."""
    return CAREWSMGatedResidualAttentionFusionModel(**params)
