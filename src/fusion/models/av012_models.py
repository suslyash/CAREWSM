"""Task-aware fusion models for AV-012 using frozen unimodal representations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from fusion.models.av011_models import AudioAnchoredFusion, _load_frozen_base


class AV012Fusion(nn.Module):
    """M1/M2/M3 trainable fusion blocks over frozen AV-010/AV-011 anchors."""

    def __init__(
        self,
        architecture: str,
        modalities: list[str] | tuple[str, ...],
        dimensions: dict[str, int],
        base_checkpoint: str,
        base_modalities: list[str] | tuple[str, ...],
        base_model: str = "concat",
        base_dimensions: dict[str, int] | None = None,
        audio_text_checkpoint: str | None = None,
        audio_text_model: str = "token_attention",
        audio_text_modalities: list[str] | tuple[str, ...] = ("audio", "text"),
        av_checkpoint: str | None = None,
        av_base_checkpoint: str | None = None,
    ) -> None:
        super().__init__()
        if architecture not in {"m1", "m2", "m3"}:
            raise ValueError(f"unsupported AV-012 architecture: {architecture}")
        self.architecture = architecture
        self.modalities = tuple(modalities)
        self.dimensions = dimensions
        self.is_avt = "text" in self.modalities
        if base_model == "av011_e4":
            self.base = AudioAnchoredFusion(
                mode="e4", modalities=("audio", "video"),
                dimensions={"audio": dimensions["audio"], "video": dimensions["video"]},
                base_checkpoint=av_base_checkpoint or base_checkpoint,
                base_modalities=("audio",), base_dimensions={"audio": dimensions["audio"]},
                base_model="concat",
            )
            state = torch.load(Path(base_checkpoint), map_location="cpu", weights_only=True)
            self.base.load_state_dict(state["model_state_dict"])
        else:
            self.base = _load_frozen_base(
                base_checkpoint, tuple(base_modalities),
                base_dimensions or {name: dimensions[name] for name in base_modalities}, base_model,
            )
        self.audio_text = None
        if audio_text_checkpoint:
            self.audio_text = _load_frozen_base(
                audio_text_checkpoint,
                tuple(audio_text_modalities),
                {name: dimensions[name] for name in audio_text_modalities},
                audio_text_model,
            )
        self.av = None
        if av_checkpoint:
            self.av = AudioAnchoredFusion(
                mode="e4", modalities=("audio", "video"),
                dimensions={"audio": dimensions["audio"], "video": dimensions["video"]},
                base_checkpoint=av_base_checkpoint or base_checkpoint,
                base_modalities=("audio",), base_dimensions={"audio": dimensions["audio"]},
                base_model="concat",
            )
            state = torch.load(Path(av_checkpoint), map_location="cpu", weights_only=True)
            self.av.load_state_dict(state["model_state_dict"])
        self._build_block()
        self._freeze()

    def _build_block(self) -> None:
        input_dim = sum(self.dimensions[name] for name in self.modalities)
        self.projections = nn.ModuleDict(
            {name: nn.Sequential(nn.LayerNorm(self.dimensions[name]), nn.Linear(self.dimensions[name], 64), nn.GELU()) for name in self.modalities}
        )
        if self.architecture == "m1":
            self.delta_heads = nn.ModuleList(
                [nn.Sequential(nn.Linear(64 * len(self.modalities), 32), nn.GELU(), nn.Linear(32, 1)) for _ in range(2)]
            )
            self.gates = nn.ModuleList([nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, 1)) for _ in range(2)])
            for head in self.delta_heads:
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
        elif self.architecture == "m2":
            self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
            self.queries = nn.Parameter(torch.zeros(2, 1, 64))
            self.norm = nn.LayerNorm(64)
            self.delta_heads = nn.ModuleList([nn.Linear(64, 1) for _ in range(2)])
            self.gates = nn.ModuleList([nn.Linear(64, 1) for _ in range(2)])
            for head in self.delta_heads + self.gates:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        else:
            expert_count = 3 if self.is_avt else 2
            self.expert_gate = nn.Sequential(nn.Linear(64 * len(self.modalities), 32), nn.GELU(), nn.Linear(32, expert_count))
            self.residual = nn.ModuleList([nn.Sequential(nn.Linear(64 * len(self.modalities), 32), nn.GELU(), nn.Linear(32, 1)) for _ in range(2)])
            nn.init.zeros_(self.expert_gate[-1].weight)
            nn.init.zeros_(self.expert_gate[-1].bias)
            for head in self.residual:
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)

    def _freeze(self) -> None:
        for module in (self.base, self.audio_text, self.av):
            if module is not None:
                module.eval()
                for parameter in module.parameters():
                    parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self._freeze()
        return self

    @staticmethod
    def _subset(batch: Any, modalities: tuple[str, ...]) -> Any:
        class View:
            pass
        view = View()
        view.inputs = {name: batch.inputs[name] for name in modalities}
        return view

    def _tokens(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        values = {name: batch.inputs[name][:, 0].float() for name in self.modalities}
        tokens = torch.stack([self.projections[name](values[name]) for name in self.modalities], dim=1)
        return tokens, torch.cat([tokens[:, i] for i in range(tokens.shape[1])], dim=1)

    def forward(self, batch: Any) -> ModelOutput:
        with torch.no_grad():
            base_logits = self.base(self._subset(batch, tuple(self.base.modalities))).preds
            at_logits = self.audio_text(self._subset(batch, tuple(self.audio_text.modalities))).preds if self.audio_text else None
            av_logits = self.av(self._subset(batch, tuple(self.av.modalities))).preds if self.av else None
        tokens, flat = self._tokens(batch)
        if self.architecture == "m1":
            deltas = []
            for task, (head, gate) in enumerate(zip(self.delta_heads, self.gates)):
                confidence = torch.stack((base_logits[:, task], base_logits[:, task].abs()), dim=1)
                deltas.append(head(flat) * torch.sigmoid(gate(confidence)))
            delta = torch.cat(deltas, dim=1)
            logits = base_logits + delta
        elif self.architecture == "m2":
            attended = []
            for task, query in enumerate(self.queries):
                q = query.unsqueeze(0).expand(tokens.shape[0], -1, -1)
                value, _ = self.attention(q, tokens, tokens)
                context = self.norm(value[:, 0])
                attended.append(self.delta_heads[task](context) * torch.sigmoid(self.gates[task](context)))
            delta = torch.cat(attended, dim=1)
            logits = base_logits + delta
        else:
            if self.is_avt:
                experts = torch.stack((base_logits, at_logits, av_logits), dim=1)
            else:
                video_only = None
                experts = torch.stack((base_logits, base_logits), dim=1)
                video_only = None
            weights = self.expert_gate(flat).softmax(-1)
            if self.is_avt:
                logits = (experts * weights.unsqueeze(-1)).sum(1)
            else:
                logits = base_logits
            delta = torch.cat([head(flat) for head in self.residual], dim=1)
            logits = logits + delta
        return ModelOutput(preds=logits, aux={"base_logits": base_logits, "delta": delta, "modality_weights": locals().get("weights")})


@MODELS.register("carewsm_av012_fusion")
def carewsm_av012_fusion(context: Any | None = None, **params: Any) -> AV012Fusion:
    del context
    return AV012Fusion(**params)
