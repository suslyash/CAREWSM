"""Static modality-token fusion; adaptations, not paper reproductions."""

from typing import Any

import torch
from torch import nn

from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from fusion.models.carewsm_trimodal_models import _TaskHeads


class StaticFusion(nn.Module):
    """Independent projections and task heads for the fixed comparisons."""

    def __init__(self, modalities, dimensions, hidden_dim=64, dropout=0.1):
        super().__init__()
        self.modalities = tuple(modalities)
        self.dimensions = dimensions
        self.hidden_dim = hidden_dim
        self.projections = nn.ModuleDict(
            {
                m: nn.Sequential(
                    nn.LayerNorm(dimensions[m]),
                    nn.Linear(dimensions[m], hidden_dim),
                    nn.GELU(),
                )
                for m in modalities
            }
        )
        self.heads = _TaskHeads(hidden_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def project(self, batch):
        values = []
        for m in self.modalities:
            x = batch.inputs[m]
            if x.ndim != 3 or x.shape[1:] != (1, self.dimensions[m]):
                raise ValueError(f"{m} requires audited static [B,1,D] inputs")
            values.append(self.projections[m](x[:, 0].float()))
        return torch.stack(values, dim=1)

    def output(self, features, **aux):
        return ModelOutput(preds=self.heads(self.dropout(features)), aux=aux)


class TextGuidedFusion(StaticFusion):
    """Text-conditioned channel refinement followed by modality weighting."""

    def __init__(self, **params):
        super().__init__(**params)
        if "text" not in self.modalities or len(self.modalities) < 2:
            raise ValueError("text-guided fusion requires text and a non-text modality")
        self.gates = nn.ModuleDict(
            {
                m: nn.Linear(2 * self.hidden_dim, self.hidden_dim)
                for m in self.modalities
                if m != "text"
            }
        )
        self.refine = nn.ModuleDict(
            {
                m: nn.Sequential(
                    nn.Linear(2 * self.hidden_dim, self.hidden_dim), nn.GELU()
                )
                for m in self.gates
            }
        )
        self.weight = nn.Linear(
            len(self.modalities) * self.hidden_dim, len(self.modalities)
        )

    def forward(self, batch):
        tokens = self.project(batch)
        text = tokens[:, self.modalities.index("text")]
        refined, gates = [], {}
        for i, m in enumerate(self.modalities):
            value = tokens[:, i]
            if m != "text":
                conditioned = torch.cat((value, text), dim=-1)
                gates[m] = torch.sigmoid(self.gates[m](conditioned))
                value = value + gates[m] * self.refine[m](conditioned)
            refined.append(value)
        refined = torch.stack(refined, dim=1)
        weights = self.weight(refined.flatten(1)).softmax(-1)
        fused = (refined * weights.unsqueeze(-1)).sum(1) + tokens.mean(1)
        return self.output(fused, channel_gates=gates, modality_weights=weights)


class ModalityTokenAttentionFusion(StaticFusion):
    """Content-dependent attention across real modalities, never across time."""

    def __init__(self, num_heads=4, **params):
        super().__init__(**params)
        if len(self.modalities) < 2:
            raise ValueError("attention requires at least two real modality tokens")
        self.attention = nn.MultiheadAttention(
            self.hidden_dim, num_heads, batch_first=True
        )
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.weight = nn.Linear(self.hidden_dim, 1, bias=False)

    def forward(self, batch):
        tokens = self.project(batch)
        attended, weights = self.attention(
            tokens, tokens, tokens, average_attn_weights=False
        )
        contextualized = self.norm(tokens + self.dropout(attended))
        modality_weights = self.weight(contextualized).softmax(1)
        fused = (contextualized * modality_weights).sum(1) + tokens.mean(1)
        return self.output(
            fused,
            attention_weights=weights,
            contextualized=contextualized,
            modality_weights=modality_weights,
        )


class SharedPrivateFusion(StaticFusion):
    """Gated common shared representation plus separately weighted private paths."""

    def __init__(self, **params):
        super().__init__(**params)
        self.shared = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(self.hidden_dim, self.hidden_dim), nn.GELU())
                for _ in self.modalities
            ]
        )
        self.private = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(self.hidden_dim, self.hidden_dim), nn.GELU())
                for _ in self.modalities
            ]
        )
        self.shared_weight = nn.Linear(self.hidden_dim, 1, bias=False)
        self.component_weight = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1, bias=False),
        )
        self.norm = nn.LayerNorm(self.hidden_dim)

    def forward(self, batch):
        tokens = self.project(batch)
        shared = torch.stack(
            [layer(tokens[:, i]) for i, layer in enumerate(self.shared)], 1
        )
        private = torch.stack(
            [layer(tokens[:, i]) for i, layer in enumerate(self.private)], 1
        )
        shared_weights = self.shared_weight(shared).softmax(1)
        common = (shared * shared_weights).sum(1)
        components = torch.cat((common.unsqueeze(1), private), dim=1)
        context = common.unsqueeze(1).expand_as(components)
        weights = self.component_weight(torch.cat((components, context), -1)).softmax(1)
        fused = self.norm((components * weights).sum(1) + tokens.mean(1))
        return self.output(
            fused,
            shared=shared,
            private=private,
            shared_weights=shared_weights,
            component_weights=weights,
        )


class ConcatenationFusion(StaticFusion):
    """Projected-input MLP control, also used for unimodal references."""

    def __init__(self, **params):
        super().__init__(**params)
        self.fusion = nn.Sequential(
            nn.Linear(len(self.modalities) * self.hidden_dim, self.hidden_dim),
            nn.GELU(),
        )

    def forward(self, batch):
        return self.output(self.fusion(self.project(batch).flatten(1)))


@MODELS.register("carewsm_advanced_text_guided")
def advanced_text_guided(context: Any | None = None, **params: Any) -> TextGuidedFusion:
    return TextGuidedFusion(**params)


@MODELS.register("carewsm_modality_token_attention")
def modality_token_attention(
    context: Any | None = None, **params: Any
) -> ModalityTokenAttentionFusion:
    return ModalityTokenAttentionFusion(**params)


@MODELS.register("carewsm_advanced_shared_private")
def advanced_shared_private(
    context: Any | None = None, **params: Any
) -> SharedPrivateFusion:
    return SharedPrivateFusion(**params)


@MODELS.register("carewsm_fusion_concat_control")
def fusion_concat_control(
    context: Any | None = None, **params: Any
) -> ConcatenationFusion:
    return ConcatenationFusion(**params)
