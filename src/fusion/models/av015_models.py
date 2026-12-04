"""Compact reliability-aware AVT residual fusion models for AV-015."""

from __future__ import annotations
from typing import Any
import torch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from torch import nn


class ReliabilityAttentionFusion(nn.Module):
    def __init__(
        self,
        architecture: str,
        disease_specific: bool = False,
        text_budget: float = 1.0,
        video_budget: float = 1.0,
        hidden_dim: int = 64,
        **_: Any,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.disease_specific = disease_specific
        self.text_budget = text_budget
        self.video_budget = video_budget
        self.suppress_text = False
        self.suppress_video = False
        dims = {"audio": 64, "video": 128, "text": 64}
        if disease_specific:
            self.projections = nn.ModuleDict(
                {
                    f"{m}_{t}_features": nn.Sequential(
                        nn.LayerNorm(d), nn.Linear(d, hidden_dim), nn.GELU()
                    )
                    for m, d in dims.items()
                    for t in ("depression", "pd")
                }
            )
        else:
            self.projections = nn.ModuleDict(
                {
                    m: nn.Sequential(
                        nn.LayerNorm(d), nn.Linear(d, hidden_dim), nn.GELU()
                    )
                    for m, d in dims.items()
                }
            )
        if architecture == "joint":
            self.attentions = nn.ModuleList(
                [nn.MultiheadAttention(hidden_dim, 4, batch_first=True)]
            )
            self.queries = nn.Parameter(torch.zeros(2, 1, hidden_dim))
            self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(2)])
            self.delta_heads = nn.ModuleList(
                [nn.Linear(hidden_dim, 1) for _ in range(2)]
            )
            self.gate_heads = nn.ModuleList(
                [nn.Linear(hidden_dim + 10, 1) for _ in range(2)]
            )
        else:
            self.attentions = nn.ModuleList(
                [
                    nn.MultiheadAttention(hidden_dim, 4, batch_first=True)
                    for _ in range(2)
                ]
            )
            self.queries = nn.Parameter(torch.zeros(4, 1, hidden_dim))
            self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(4)])
            self.delta_heads = nn.ModuleList(
                [nn.Linear(hidden_dim, 1) for _ in range(4)]
            )
            self.gate_heads = nn.ModuleList(
                [nn.Linear(hidden_dim + 5, 1) for _ in range(4)]
            )
        for head in self.delta_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        for head in self.gate_heads:
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, -1.38629436112)

    def _feature(self, batch: Any, modality: str, task: str) -> torch.Tensor:
        feature_name = "depression" if task == "depression" else "pd"
        key = (
            f"{modality}_{feature_name}_features" if self.disease_specific else modality
        )
        return self.projections[key](batch.inputs[key][:, 0].float())

    def _reliability(self, batch: Any, modality: str, task_index: int) -> torch.Tensor:
        audio = batch.inputs["audio_logits"][:, 0, task_index].float()
        other = batch.inputs[f"{modality}_logits"][:, 0, task_index].float()
        return (
            torch.stack((audio, other, audio.abs(), other.abs(), other - audio), dim=1)
            / 4.0
        )

    def _context(
        self,
        query: torch.Tensor,
        tokens: torch.Tensor,
        attention: nn.MultiheadAttention,
        norm: nn.LayerNorm,
    ) -> torch.Tensor:
        q = query.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        value, _ = attention(q, tokens, tokens)
        return norm(value[:, 0])

    def forward(self, batch: Any) -> ModelOutput:
        tasks = ("depression", "parkinson")
        base = batch.inputs["audio_logits"][:, 0].float()
        deltas, gates, text_delta, video_delta = [], [], [], []
        if self.architecture == "joint":
            for i, task in enumerate(tasks):
                tokens = torch.stack(
                    [self._feature(batch, m, task) for m in ("audio", "video", "text")],
                    dim=1,
                )
                context = self._context(
                    self.queries[i], tokens, self.attentions[0], self.norms[i]
                )
                reliability = torch.cat(
                    (
                        self._reliability(batch, "text", i),
                        self._reliability(batch, "video", i),
                    ),
                    dim=1,
                )
                gate = torch.sigmoid(
                    self.gate_heads[i](torch.cat((context, reliability), dim=1))
                )
                delta = 2.0 * gate * torch.tanh(self.delta_heads[i](context))
                deltas.append(delta)
                gates.append(gate)
            correction = torch.cat(deltas, dim=1)
        else:
            branch_values = []
            for branch, modality, budget in (
                (0, "text", self.text_budget),
                (1, "video", self.video_budget),
            ):
                values = []
                for i, task in enumerate(tasks):
                    tokens = torch.stack(
                        [
                            self._feature(batch, "audio", task),
                            self._feature(batch, modality, task),
                        ],
                        dim=1,
                    )
                    context = self._context(
                        self.queries[2 * branch + i],
                        tokens,
                        self.attentions[branch],
                        self.norms[2 * branch + i],
                    )
                    rel = self._reliability(batch, modality, i)
                    gate = torch.sigmoid(
                        self.gate_heads[2 * branch + i](
                            torch.cat((context, rel), dim=1)
                        )
                    )
                    correction = (
                        budget
                        * gate
                        * torch.tanh(self.delta_heads[2 * branch + i](context))
                    )
                    if (modality == "text" and self.suppress_text) or (
                        modality == "video" and self.suppress_video
                    ):
                        correction = torch.zeros_like(correction)
                    values.append(correction)
                    gates.append(gate)
                branch_values.append(torch.cat(values, dim=1))
            text_delta, video_delta = branch_values
            correction = text_delta + video_delta
        return ModelOutput(
            preds=base + correction,
            aux={
                "base_logits": base,
                "delta": correction,
                "gate": torch.cat(gates, dim=1),
                "text_delta": text_delta,
                "video_delta": video_delta,
            },
        )


@MODELS.register("carewsm_av015_g1")
def carewsm_av015_g1(
    context: Any | None = None, **params: Any
) -> ReliabilityAttentionFusion:
    del context
    return ReliabilityAttentionFusion("joint", **params)


@MODELS.register("carewsm_av015_g2")
def carewsm_av015_g2(
    context: Any | None = None, **params: Any
) -> ReliabilityAttentionFusion:
    del context
    return ReliabilityAttentionFusion("dual", **params)


@MODELS.register("carewsm_av015_g3")
def carewsm_av015_g3(
    context: Any | None = None, **params: Any
) -> ReliabilityAttentionFusion:
    del context
    return ReliabilityAttentionFusion("dual", **params)


@MODELS.register("carewsm_av015_g4")
def carewsm_av015_g4(
    context: Any | None = None, **params: Any
) -> ReliabilityAttentionFusion:
    del context
    return ReliabilityAttentionFusion("dual", disease_specific=True, **params)
