"""VT012 Video--Text feature anchored fusion models."""

from __future__ import annotations

from typing import Any

import torch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from torch import nn


class VT012FeatureAnchoredM2(nn.Module):
    """Correct a stored Video, Text, or Audio logit with Video--Text features."""

    def __init__(self, anchor: str = "video") -> None:
        super().__init__()
        if anchor not in {"video", "text", "audio"}:
            raise ValueError("anchor must be video, text, or audio")
        self.anchor = anchor
        self.projections = nn.ModuleDict(
            {
                "video": nn.Sequential(
                    nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU()
                ),
                "text": nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64), nn.GELU()),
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
                for name in ("video", "text")
            ],
            dim=1,
        )
        corrections = []
        gates = []
        for task, query in enumerate(self.queries):
            expanded = query.unsqueeze(0).expand(tokens.shape[0], -1, -1)
            value, _ = self.attention(expanded, tokens, tokens)
            context = self.norm(value[:, 0])
            gate = torch.sigmoid(self.gates[task](context))
            corrections.append(self.delta_heads[task](context) * gate)
            gates.append(gate)
        delta = torch.cat(corrections, dim=1)
        base = batch.inputs[f"{self.anchor}_logits"][:, 0].float()
        return ModelOutput(
            preds=base + delta,
            aux={"base_logits": base, "delta": delta, "gate": torch.cat(gates, dim=1)},
        )


@MODELS.register("carewsm_vt012_feature_anchored_m2")
def carewsm_vt012_feature_anchored_m2(
    context: Any | None = None, **params: Any
) -> VT012FeatureAnchoredM2:
    del context
    return VT012FeatureAnchoredM2(**params)
