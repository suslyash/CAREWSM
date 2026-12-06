"""AV-012 feature-level M2 with raw audio logits supplied by the Dataset."""

from typing import Any

import torch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from torch import nn


class FeatureAnchoredM2(nn.Module):
    """Two feature tokens and task queries correct stored Depression/PD logits."""

    def __init__(self) -> None:
        super().__init__()
        self.projections = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.LayerNorm(dimension), nn.Linear(dimension, 64), nn.GELU()
                )
                for name, dimension in (("audio", 64), ("video", 128))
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

    def forward(self, batch: Any) -> ModelOutput:
        tokens = torch.stack(
            [
                projection(batch.inputs[name][:, 0].float())
                for name, projection in self.projections.items()
            ],
            dim=1,
        )
        corrections = []
        for task, query in enumerate(self.queries):
            q = query.unsqueeze(0).expand(tokens.shape[0], -1, -1)
            value, _ = self.attention(q, tokens, tokens)
            context = self.norm(value[:, 0])
            corrections.append(
                self.delta_heads[task](context)
                * torch.sigmoid(self.gates[task](context))
            )
        delta = torch.cat(corrections, dim=1)
        base_logits = batch.inputs["audio_logits"][:, 0]
        return ModelOutput(
            preds=base_logits + delta,
            aux={"base_logits": base_logits, "delta": delta},
        )


@MODELS.register("carewsm_feature_anchored_m2")
def carewsm_feature_anchored_m2(
    context: Any | None = None, **params: Any
) -> FeatureAnchoredM2:
    del context
    return FeatureAnchoredM2(**params)
