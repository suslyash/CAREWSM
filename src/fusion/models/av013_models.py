"""AV-013 trimodal feature-anchored M2 model."""

from __future__ import annotations

from typing import Any

import torch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from torch import nn


def _projection(dimension: int) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, 64), nn.GELU())


class TrimodalFeatureAnchoredM2(nn.Module):
    """Use Audio, Video and Text feature tokens to correct Audio logits."""

    def __init__(self) -> None:
        super().__init__()
        self.projections = nn.ModuleDict(
            {
                "audio": _projection(64),
                "video": _projection(128),
                "text": _projection(64),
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
                self.projections[name](batch.inputs[name][:, 0].float())
                for name in ("audio", "video", "text")
            ],
            dim=1,
        )
        corrections = []
        gates = []
        for task, query in enumerate(self.queries):
            expanded = query.unsqueeze(0).expand(tokens.shape[0], -1, -1)
            value, _ = self.attention(expanded, tokens, tokens)
            context = self.norm(value[:, 0])
            corrections.append(self.delta_heads[task](context))
            gates.append(torch.sigmoid(self.gates[task](context)))
        delta = torch.cat(corrections, dim=1)
        gate = torch.cat(gates, dim=1)
        base = batch.inputs["audio_logits"][:, 0]
        return ModelOutput(
            preds=base + gate * delta,
            aux={"base_logits": base, "delta": delta, "gate": gate},
        )


@MODELS.register("carewsm_trimodal_feature_anchored_m2")
def carewsm_trimodal_feature_anchored_m2(
    context: Any | None = None, **params: Any
) -> TrimodalFeatureAnchoredM2:
    del context, params
    return TrimodalFeatureAnchoredM2()
