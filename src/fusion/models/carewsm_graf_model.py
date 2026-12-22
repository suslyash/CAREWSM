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
        hidden_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.0,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()

        if not feature_dimensions:
            raise ValueError("Configure at least one attention source")

        if hidden_dim <= 0 or num_heads <= 0:
            raise ValueError("hidden_dim and num_heads must be positive")

        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        if not 0.0 <= residual_scale <= 1.0:
            raise ValueError("residual_scale must be in [0, 1]")

        self.anchor_modality = anchor_modality
        self.residual_scale = residual_scale

        self.projections = nn.ModuleDict(
            {
                modality: nn.Sequential(
                    nn.LayerNorm(dimension),
                    nn.Linear(dimension, hidden_dim),
                    nn.GELU(),
                )
                for modality, dimension in feature_dimensions.items()
            }
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.queries = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(1, hidden_dim))
                for _ in range(2)
            ]
        )

        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.delta_heads = nn.ModuleList(
            [nn.Linear(hidden_dim, 1) for _ in range(2)]
        )

        self.gates = nn.ModuleList(
            [nn.Linear(hidden_dim, 1) for _ in range(2)]
        )

        for head in self.delta_heads + self.gates:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, batch: Batch) -> ModelOutput:
        for source in self.projections:
            features = batch.inputs[f"{source}_features"]

            if features.ndim != 3 or features.shape[1] != 1:
                raise ValueError(
                    f"GRAF requires singleton "
                    f"{source}_features [batch, 1, channels]"
                )

        tokens = torch.stack(
            [
                projection(
                    batch.inputs[f"{source}_features"][:, 0].float()
                )
                for source, projection in self.projections.items()
            ],
            dim=1,
        )

        deltas = []
        gates = []

        for task, query in enumerate(self.queries):
            expanded_query = query.unsqueeze(0).expand(
                tokens.shape[0], -1, -1
            )

            attended, _ = self.attention(
                expanded_query,
                tokens,
                tokens,
            )

            context = self.norm(attended[:, 0])
            context = self.dropout(context)

            deltas.append(self.delta_heads[task](context))
            gates.append(torch.sigmoid(self.gates[task](context)))

        raw_delta = torch.cat(deltas, dim=1)
        gate = torch.cat(gates, dim=1)

        correction = raw_delta * gate * self.residual_scale

        base_logits = batch.inputs[
            f"{self.anchor_modality}_logits"
        ].float()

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
    context: Any | None = None,
    **params: Any,
) -> CAREWSMGatedResidualAttentionFusionModel:
    """Build the GRAF model from its configured features and anchor."""

    return CAREWSMGatedResidualAttentionFusionModel(**params)