"""AV-016 Audio-anchored AVT fusion with asymmetric training dropout."""

from __future__ import annotations

from typing import Any

import torch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from torch import nn


class AsymmetricModalityDropoutFusion(nn.Module):
    """Three-token AVT residual correction around stored Audio logits."""

    def __init__(
        self,
        audio_dropout: float = 0.0,
        video_dropout: float = 0.0,
        text_dropout: float = 0.0,
        hidden_dim: int = 64,
        **_: Any,
    ) -> None:
        super().__init__()
        if text_dropout != 0.0:
            raise ValueError("AV-016 keeps Text active")
        self.dropout_rates = (
            float(audio_dropout),
            float(video_dropout),
            float(text_dropout),
        )
        self.projections = nn.ModuleDict(
            {
                "audio": nn.Sequential(
                    nn.LayerNorm(64), nn.Linear(64, hidden_dim), nn.GELU()
                ),
                "video": nn.Sequential(
                    nn.LayerNorm(128), nn.Linear(128, hidden_dim), nn.GELU()
                ),
                "text": nn.Sequential(
                    nn.LayerNorm(64), nn.Linear(64, hidden_dim), nn.GELU()
                ),
            }
        )
        self.attention = nn.MultiheadAttention(hidden_dim, 4, batch_first=True)
        self.queries = nn.Parameter(torch.zeros(2, 1, hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)
        self.delta_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(2)])
        self.gate_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(2)])
        for head in self.delta_heads + self.gate_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self._dropout_counts = torch.zeros(3, dtype=torch.long)
        self._dropout_total = 0
        self._fixed_mask: torch.Tensor | None = None

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def reset_dropout_statistics(self) -> None:
        self._dropout_counts.zero_()
        self._dropout_total = 0

    def dropout_statistics(self) -> dict[str, float | int]:
        total = max(self._dropout_total, 1)
        return {
            "samples": self._dropout_total,
            "audio_dropped": int(self._dropout_counts[0]),
            "video_dropped": int(self._dropout_counts[1]),
            "text_dropped": int(self._dropout_counts[2]),
            "audio_rate": float(self._dropout_counts[0]) / total,
            "video_rate": float(self._dropout_counts[1]) / total,
            "text_rate": float(self._dropout_counts[2]) / total,
        }

    def set_fixed_mask(self, mask: torch.Tensor | None) -> None:
        """Set an explicit [B, 3] attention mask for deterministic diagnostics."""
        self._fixed_mask = None if mask is None else mask.bool()

    def _mask(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self._fixed_mask is not None:
            if self._fixed_mask.shape != (batch_size, 3):
                raise ValueError("fixed modality mask must have shape [B, 3]")
            return self._fixed_mask.to(device)
        if not self.training:
            return torch.zeros((batch_size, 3), dtype=torch.bool, device=device)
        probabilities = torch.tensor(self.dropout_rates, device=device)
        mask = torch.rand((batch_size, 3), device=device) < probabilities
        mask[:, 2] = False
        self._dropout_counts += mask.detach().cpu().sum(dim=0).to(torch.long)
        self._dropout_total += batch_size
        return mask

    def forward(self, batch: Any) -> ModelOutput:
        inputs = batch.inputs
        tokens = torch.stack(
            [
                self.projections[name](inputs[name][:, 0].float())
                for name in ("audio", "video", "text")
            ],
            dim=1,
        )
        mask = self._mask(tokens.shape[0], tokens.device)
        corrections = []
        gates = []
        for task, query in enumerate(self.queries):
            query_batch = query.unsqueeze(0).expand(tokens.shape[0], -1, -1)
            value, _ = self.attention(
                query_batch, tokens, tokens, key_padding_mask=mask
            )
            context = self.norm(value[:, 0])
            delta = self.delta_heads[task](context)
            gate = torch.sigmoid(self.gate_heads[task](context))
            corrections.append(gate * delta)
            gates.append(gate)
        residual = torch.cat(corrections, dim=1)
        base_logits = inputs["audio_logits"][:, 0].float()
        return ModelOutput(
            preds=base_logits + residual,
            aux={
                "base_logits": base_logits,
                "delta": residual,
                "gate": torch.cat(gates, dim=1),
                "drop_mask": mask,
            },
        )


@MODELS.register("carewsm_av016")
def carewsm_av016(
    context: Any | None = None, **params: Any
) -> AsymmetricModalityDropoutFusion:
    del context
    return AsymmetricModalityDropoutFusion(**params)
