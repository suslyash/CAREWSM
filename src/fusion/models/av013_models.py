"""AV-013 trimodal residual fusion models over stored feature artifacts."""

from typing import Any

import torch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from torch import nn


def _projection(dimension: int) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, 64), nn.GELU())


class _AudioVideoBranch(nn.Module):
    """The AV-012 Feature Anchor attention block, shared by H1 and H3."""

    def __init__(self) -> None:
        super().__init__()
        self.projections = nn.ModuleDict(
            {"audio": _projection(64), "video": _projection(128)}
        )
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.queries = nn.Parameter(torch.zeros(2, 1, 64))
        self.norm = nn.LayerNorm(64)
        self.delta_heads = nn.ModuleList([nn.Linear(64, 1) for _ in range(2)])
        self.gates = nn.ModuleList([nn.Linear(64, 1) for _ in range(2)])
        self._zero_heads(self.delta_heads)
        self._zero_heads(self.gates)

    @staticmethod
    def _zero_heads(heads: nn.ModuleList) -> None:
        for head in heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self, batch: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = torch.stack(
            [
                self.projections[name](batch.inputs[name][:, 0].float())
                for name in ("audio", "video")
            ],
            dim=1,
        )
        contexts, deltas, gates = [], [], []
        for task, query in enumerate(self.queries):
            q = query.unsqueeze(0).expand(tokens.shape[0], -1, -1)
            value, _ = self.attention(q, tokens, tokens)
            context = self.norm(value[:, 0])
            delta = self.delta_heads[task](context)
            gate = torch.sigmoid(self.gates[task](context))
            contexts.append(context)
            deltas.append(delta)
            gates.append(gate)
        context = torch.stack(contexts, dim=1)
        delta = torch.cat(deltas, dim=1)
        gate = torch.cat(gates, dim=1)
        base = batch.inputs["audio_logits"][:, 0]
        return base + gate * delta, context, delta, gate


class HierarchicalTextResidual(nn.Module):
    """AV attention followed by task-specific feature-level text residuals."""

    def __init__(self, reliability: bool = False) -> None:
        super().__init__()
        self.av = _AudioVideoBranch()
        self.text_projection = _projection(64)
        self.text_interaction = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(192, 64), nn.GELU(), nn.Dropout(0.1))
                for _ in range(2)
            ]
        )
        self.text_delta_heads = nn.ModuleList([nn.Linear(64, 1) for _ in range(2)])
        self.reliability = reliability
        gate_input = 69 if reliability else 64
        self.text_gate_heads = nn.ModuleList(
            [nn.Linear(gate_input, 1) for _ in range(2)]
        )
        for heads in (self.text_delta_heads, self.text_gate_heads):
            self._zero_heads(heads)

    @staticmethod
    def _zero_heads(heads: nn.ModuleList) -> None:
        for head in heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, batch: Any, *, disable_text: bool = False) -> ModelOutput:
        av_logits, av_context, av_delta, av_gate = self.av(batch)
        text = self.text_projection(batch.inputs["text"][:, 0].float())
        text_deltas, text_gates = [], []
        for task in range(2):
            context = av_context[:, task]
            interaction = torch.cat((context, text, context * text), dim=1)
            hidden = self.text_interaction[task](interaction)
            delta = self.text_delta_heads[task](hidden)
            gate_input = hidden
            if self.reliability:
                audio = batch.inputs["audio_logits"][:, 0, task]
                video = batch.inputs["video_logits"][:, 0, task]
                text_logit = batch.inputs["text_logits"][:, 0, task]
                reliability_values = torch.tanh(
                    torch.stack(
                        (
                            audio,
                            video,
                            text_logit,
                            (audio - video).abs(),
                            (audio - text_logit).abs(),
                        ),
                        dim=1,
                    )
                )
                gate_input = torch.cat((hidden, reliability_values), dim=1)
            gate = torch.sigmoid(self.text_gate_heads[task](gate_input))
            text_deltas.append(delta)
            text_gates.append(gate)
        text_delta = torch.cat(text_deltas, dim=1)
        text_gate = torch.cat(text_gates, dim=1)
        prediction = av_logits if disable_text else av_logits + text_gate * text_delta
        return ModelOutput(
            preds=prediction,
            aux={
                "base_logits": batch.inputs["audio_logits"][:, 0],
                "av_logits": av_logits,
                "av_delta": av_delta,
                "text_delta": text_delta,
                "av_gate": av_gate,
                "text_gate": text_gate,
            },
        )


class TrimodalFeatureAnchoredM2(nn.Module):
    """Direct trimodal Feature Anchor extension using three feature tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.projections = nn.ModuleDict(
            {
                name: _projection(dimension)
                for name, dimension in (("audio", 64), ("video", 128), ("text", 64))
            }
        )
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.queries = nn.Parameter(torch.zeros(2, 1, 64))
        self.norm = nn.LayerNorm(64)
        self.delta_heads = nn.ModuleList([nn.Linear(64, 1) for _ in range(2)])
        self.gates = nn.ModuleList([nn.Linear(64, 1) for _ in range(2)])
        for heads in (self.delta_heads, self.gates):
            for head in heads:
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
        deltas, gates = [], []
        for task, query in enumerate(self.queries):
            q = query.unsqueeze(0).expand(tokens.shape[0], -1, -1)
            value, _ = self.attention(q, tokens, tokens)
            context = self.norm(value[:, 0])
            deltas.append(self.delta_heads[task](context))
            gates.append(torch.sigmoid(self.gates[task](context)))
        delta = torch.cat(deltas, dim=1)
        gate = torch.cat(gates, dim=1)
        base = batch.inputs["audio_logits"][:, 0]
        return ModelOutput(
            preds=base + gate * delta,
            aux={"base_logits": base, "delta": delta, "gate": gate},
        )


@MODELS.register("carewsm_hierarchical_text_residual")
def carewsm_hierarchical_text_residual(
    context: Any | None = None, **params: Any
) -> HierarchicalTextResidual:
    del context
    return HierarchicalTextResidual(**params)


@MODELS.register("carewsm_trimodal_feature_anchored_m2")
def carewsm_trimodal_feature_anchored_m2(
    context: Any | None = None, **params: Any
) -> TrimodalFeatureAnchoredM2:
    del context
    return TrimodalFeatureAnchoredM2(**params)


@MODELS.register("carewsm_reliability_text_residual")
def carewsm_reliability_text_residual(
    context: Any | None = None, **params: Any
) -> HierarchicalTextResidual:
    del context
    params["reliability"] = True
    return HierarchicalTextResidual(**params)
