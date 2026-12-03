"""Audio-anchored residual fusion models for the AV-011 study."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from fusion.models.carewsm_advanced_fusion_models import (
    ConcatenationFusion,
    ModalityTokenAttentionFusion,
)


def _load_frozen_base(
    checkpoint: str,
    modalities: tuple[str, ...],
    dimensions: dict[str, int],
    model_name: str = "concat",
) -> nn.Module:
    model_class = {
        "concat": ConcatenationFusion,
        "token_attention": ModalityTokenAttentionFusion,
    }[model_name]
    model = model_class(
        modalities=modalities,
        dimensions=dimensions,
        hidden_dim=64,
        dropout=0.1,
    )
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return model


class AudioAnchoredFusion(nn.Module):
    """Keep a selected frozen forecast and learn only a small video correction."""

    def __init__(
        self,
        mode: str,
        modalities: list[str] | tuple[str, ...],
        dimensions: dict[str, int],
        base_checkpoint: str,
        base_modalities: list[str] | tuple[str, ...] = ("audio",),
        base_dimensions: dict[str, int] | None = None,
        base_model: str = "concat",
        video_checkpoint: str | None = None,
        video_base_modalities: list[str] | tuple[str, ...] = ("video",),
        video_base_dimensions: dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        if mode not in {"e1", "e2", "e3", "e4"}:
            raise ValueError(f"unsupported AV-011 mode: {mode}")
        self.mode = mode
        self.modalities = tuple(modalities)
        self.dimensions = dimensions
        base_modalities = tuple(base_modalities)
        self.base = _load_frozen_base(
            base_checkpoint,
            base_modalities,
            base_dimensions or {name: dimensions[name] for name in base_modalities},
            base_model,
        )
        self.video_base = None
        if mode == "e1":
            if video_checkpoint is None:
                raise ValueError("E1 requires a frozen video checkpoint")
            self.video_base = _load_frozen_base(
                video_checkpoint,
                tuple(video_base_modalities),
                video_base_dimensions or {name: dimensions[name] for name in video_base_modalities},
                "concat",
            )
        self.correction = None
        self.gates = None
        self.projections = None
        if mode == "e2":
            self.correction = nn.Sequential(nn.Linear(128, 16), nn.GELU(), nn.Linear(16, 2))
            nn.init.zeros_(self.correction[-1].weight)
            nn.init.zeros_(self.correction[-1].bias)
        elif mode == "e3":
            self.correction = nn.ModuleList(
                [nn.Sequential(nn.Linear(128, 16), nn.GELU(), nn.Linear(16, 1)) for _ in range(2)]
            )
            for head in self.correction:
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
            self.gates = nn.ModuleList([nn.Linear(2, 1) for _ in range(2)])
            for gate in self.gates:
                nn.init.zeros_(gate.weight)
                nn.init.constant_(gate.bias, 0.0)
        elif mode == "e4":
            self.projections = nn.ModuleDict(
                {name: nn.Linear(dimensions[name], 8) for name in self.modalities}
            )
            delta_dim = 2 if len(self.modalities) == 2 else 5
            self.delta = nn.Linear(delta_dim * 8 if len(self.modalities) == 2 else delta_dim * 8, 2)
            nn.init.zeros_(self.delta.weight)
            nn.init.zeros_(self.delta.bias)
        self._freeze_base()

    def _freeze_base(self) -> None:
        self.base.eval()
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        if self.video_base is not None:
            self.video_base.eval()
            for parameter in self.video_base.parameters():
                parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self._freeze_base()
        return self

    @staticmethod
    def _subset(batch: Any, modalities: tuple[str, ...]) -> Any:
        class View:
            pass

        view = View()
        view.inputs = {name: batch.inputs[name] for name in modalities}
        return view

    def forward(self, batch: Any) -> ModelOutput:
        with torch.no_grad():
            base_output = self.base(self._subset(batch, tuple(self.base.modalities)))
        base_logits = base_output.preds
        if self.mode == "e1":
            with torch.no_grad():
                video_logits = self.video_base(self._subset(batch, tuple(self.video_base.modalities))).preds
                probability = 0.9 * torch.sigmoid(base_logits) + 0.1 * torch.sigmoid(video_logits)
                probability = probability.clamp(1e-6, 1.0 - 1e-6)
                logits = torch.logit(probability)
            return ModelOutput(preds=logits, aux={"base_logits": base_logits})
        if self.mode == "e2":
            delta = self.correction(batch.inputs["video"][:, 0].float())
        elif self.mode == "e3":
            features = (batch.inputs["video_depression_features"][:, 0].float(), batch.inputs["video_pd_features"][:, 0].float())
            delta = torch.cat(
                [head(value) * torch.sigmoid(gate(torch.stack((base_logits[:, i], base_logits[:, i].abs()), dim=1))) for i, (head, gate, value) in enumerate(zip(self.correction, self.gates, features))],
                dim=1,
            )
        else:
            projected = {name: self.projections[name](batch.inputs[name][:, 0].float()) for name in self.modalities}
            audio, video = projected["audio"], projected["video"]
            parts = [video, audio * video]
            if "text" in projected:
                text = projected["text"]
                parts.extend((text, audio * text, video * text))
            delta = self.delta(torch.cat(parts, dim=1))
        return ModelOutput(preds=base_logits + delta, aux={"base_logits": base_logits, "delta": delta})


@MODELS.register("carewsm_av011_audio_anchored")
def carewsm_av011_audio_anchored(context: Any | None = None, **params: Any) -> AudioAnchoredFusion:
    del context
    return AudioAnchoredFusion(**params)
