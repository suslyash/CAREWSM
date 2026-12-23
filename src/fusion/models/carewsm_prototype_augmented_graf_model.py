"""Gated residual attention with task-specific disease prototype scores."""

from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel
from torch import nn


class CAREWSMPrototypeAugmentedGRAFModel(BaseModel):
    """Correct anchor logits using attended features and prototype similarities."""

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

        if any(dimension <= 0 for dimension in feature_dimensions.values()):
            raise ValueError("Feature dimensions must be positive")

        if hidden_dim <= 0 or num_heads <= 0:
            raise ValueError("hidden_dim and num_heads must be positive")

        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        if not 0.0 <= residual_scale <= 1.0:
            raise ValueError("residual_scale must be in [0, 1]")

        self.feature_dimensions = dict(feature_dimensions)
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
            [nn.Parameter(torch.zeros(1, hidden_dim)) for _ in range(2)]
        )

        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        context_dim = hidden_dim + len(feature_dimensions)
        self.delta_heads = nn.ModuleList([nn.Linear(context_dim, 1) for _ in range(2)])
        self.gates = nn.ModuleList([nn.Linear(context_dim, 1) for _ in range(2)])

        for head in self.delta_heads + self.gates:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, batch: Batch) -> ModelOutput:
        """Return the anchor logits plus gated task-specific corrections."""
        anchor_key = f"{self.anchor_modality}_logits"
        anchor_logits = batch.inputs.get(anchor_key)
        if (
            anchor_logits is None
            or anchor_logits.ndim != 2
            or anchor_logits.shape[1] != 2
        ):
            raise ValueError(f"Expected {anchor_key} [batch, 2]")

        base_logits = anchor_logits.float()
        batch_size = base_logits.shape[0]
        projected_features = []
        prototype_scores = []
        for modality, projection in self.projections.items():
            feature_key = f"{modality}_features"
            features = batch.inputs.get(feature_key)
            width = self.feature_dimensions[modality]
            if features is None or features.shape != (batch_size, 1, width):
                raise ValueError(f"Expected {feature_key} [{batch_size}, 1, {width}]")

            score_key = f"{modality}_prototype_scores"
            scores = batch.inputs.get(score_key)
            if scores is None or scores.shape != (batch_size, 2):
                raise ValueError(f"Expected {score_key} [{batch_size}, 2]")

            projected_features.append(projection(features[:, 0].float()))
            prototype_scores.append(scores.float())

        tokens = torch.stack(projected_features, dim=1)
        task_scores = torch.stack(prototype_scores, dim=-1)

        deltas = []
        gates = []

        for task, query in enumerate(self.queries):
            expanded_query = query.unsqueeze(0).expand(batch_size, -1, -1)

            attended, _ = self.attention(
                expanded_query,
                tokens,
                tokens,
            )

            context = self.norm(attended[:, 0])
            context = self.dropout(context)
            context = torch.cat((context, task_scores[:, task]), dim=-1)

            deltas.append(self.delta_heads[task](context))
            gates.append(torch.sigmoid(self.gates[task](context)))

        raw_delta = torch.cat(deltas, dim=1)
        gate = torch.cat(gates, dim=1)

        correction = raw_delta * gate * self.residual_scale

        return ModelOutput(
            preds=base_logits + correction,
            aux={
                "base_logits": base_logits,
                "delta": raw_delta,
                "gate": gate,
            },
        )


@MODELS.register("carewsm_prototype_augmented_graf_model")
def carewsm_prototype_augmented_graf_model(
    context: Any | None = None,
    **params: Any,
) -> CAREWSMPrototypeAugmentedGRAFModel:
    """Build prototype-augmented GRAF for the configured sources and anchor."""

    return CAREWSMPrototypeAugmentedGRAFModel(**params)
