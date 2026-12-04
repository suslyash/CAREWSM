"""AV-012 FeatureAnchoredM2 with Text substituted for Video."""

from __future__ import annotations

from typing import Any

import torch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from torch import nn


class AT012FeatureAnchoredM2(nn.Module):
    """Original two-token FeatureAnchoredM2 using Audio and Text features."""

    def __init__(self) -> None:
        super().__init__()
        self.projections = nn.ModuleDict(
            {
                "audio": nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64), nn.GELU()),
                "text": nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64), nn.GELU()),
            }
        )
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.queries = nn.Parameter(torch.zeros(2, 1, 64))
        self.norm = nn.LayerNorm(64)
        self.delta_heads = nn.ModuleList([nn.Linear(64, 1) for _ in range(2)])
        self.gates = nn.ModuleList([nn.Linear(64, 1) for _ in range(2)])
        for head in self.delta_heads + self.gates:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, batch: Any) -> ModelOutput:
        tokens = torch.stack(
            [
                self.projections[name](batch.inputs[name][:, 0].float())
                for name in ("audio", "text")
            ],
            dim=1,
        )
        corrections = []
        gate_values = []
        for task, query in enumerate(self.queries):
            expanded = query.unsqueeze(0).expand(tokens.shape[0], -1, -1)
            value, _ = self.attention(expanded, tokens, tokens)
            context = self.norm(value[:, 0])
            gate = torch.sigmoid(self.gates[task](context))
            corrections.append(self.delta_heads[task](context) * gate)
            gate_values.append(gate)
        delta = torch.cat(corrections, dim=1)
        base_logits = batch.inputs["audio_logits"][:, 0]
        return ModelOutput(
            preds=base_logits + delta,
            aux={
                "base_logits": base_logits,
                "delta": delta,
                "gate": torch.cat(gate_values, dim=1),
            },
        )


@MODELS.register("carewsm_at012_feature_anchored_m2")
def carewsm_at012_feature_anchored_m2(
    context: Any | None = None, **params: Any
) -> AT012FeatureAnchoredM2:
    del context, params
    return AT012FeatureAnchoredM2()
