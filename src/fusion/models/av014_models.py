"""Disease-specific audio-anchored cross-modal fusion for AV-014."""

from __future__ import annotations

from typing import Any

import torch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from torch import nn


class DiseaseSpecificAudioAnchoredFusion(nn.Module):
    """Fuse modality/task features and apply a gated residual to audio logits."""

    def __init__(
        self,
        modalities: list[str] | tuple[str, ...],
        dimensions: dict[str, int],
        use_shared_features: bool = True,
        audio_anchor: bool = True,
        reliability_gate: bool = True,
        hidden_dim: int = 64,
        attention_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.modalities = tuple(modalities)
        self.use_shared_features = use_shared_features
        self.audio_anchor = audio_anchor
        self.reliability_gate = reliability_gate
        self.tasks = ("depression", "pd")
        self.shared = nn.ModuleDict()
        if use_shared_features:
            self.shared = nn.ModuleDict(
                {
                    modality: self._projection(dimensions[modality], hidden_dim)
                    for modality in self.modalities
                }
            )
        self.task_projections = nn.ModuleDict(
            {
                f"{modality}_{task}": self._projection(dimensions[modality], hidden_dim)
                for modality in self.modalities
                for task in self.tasks
            }
        )
        token_input = hidden_dim * (2 if use_shared_features else 1)
        self.token_projections = nn.ModuleDict(
            {
                f"{modality}_{task}": nn.Sequential(
                    nn.Linear(token_input, hidden_dim),
                    nn.GELU(),
                    nn.LayerNorm(hidden_dim),
                )
                for modality in self.modalities
                for task in self.tasks
            }
        )
        self.attention = nn.ModuleDict(
            {
                task: nn.MultiheadAttention(
                    hidden_dim, attention_heads, batch_first=True
                )
                for task in self.tasks
            }
        )
        self.norms = nn.ModuleDict(
            {task: nn.LayerNorm(hidden_dim) for task in self.tasks}
        )
        pair_count = len(self.modalities) * (len(self.modalities) - 1) // 2
        fusion_dim = hidden_dim * (len(self.modalities) + pair_count)
        self.fusion_heads = nn.ModuleDict(
            {
                task: nn.Sequential(
                    nn.Linear(fusion_dim, 128),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(128, hidden_dim),
                    nn.GELU(),
                )
                for task in self.tasks
            }
        )
        reliability_size = (
            1
            + (len(self.modalities) - 1)
            + len(self.modalities) * (len(self.modalities) - 1) // 2
        )
        gate_input = hidden_dim + (reliability_size if reliability_gate else 0)
        self.delta_heads = nn.ModuleDict(
            {task: nn.Linear(hidden_dim, 1) for task in self.tasks}
        )
        self.gate_heads = nn.ModuleDict(
            {task: nn.Linear(gate_input, 1) for task in self.tasks}
        )
        for head in self.delta_heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        for head in self.gate_heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    @staticmethod
    def _projection(input_dim: int, hidden_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU()
        )

    def _feature(self, batch: Any, modality: str, task: str) -> torch.Tensor:
        key = f"{modality}_{task}_features"
        value = batch.inputs[key][:, 0].float()
        task_value = self.task_projections[f"{modality}_{task}"](value)
        if not self.use_shared_features:
            return task_value
        shared = self.shared[modality](batch.inputs[modality][:, 0].float())
        return self.token_projections[f"{modality}_{task}"](
            torch.cat((shared, task_value), dim=1)
        )

    def _reliability(self, batch: Any, task_index: int) -> torch.Tensor:
        logits = {
            modality: batch.inputs[f"{modality}_logits"][:, 0].float()
            for modality in self.modalities
        }
        values = [logits["audio"][:, task_index]]
        for modality in self.modalities:
            if modality != "audio":
                values.append(logits[modality][:, task_index])
        for left_index, left in enumerate(self.modalities):
            for right in self.modalities[left_index + 1 :]:
                values.append(
                    (logits[left][:, task_index] - logits[right][:, task_index]).abs()
                )
        return torch.tanh(torch.stack(values, dim=1))

    def forward(self, batch: Any) -> ModelOutput:
        deltas, gates, effective = [], [], []
        for task_index, task in enumerate(self.tasks):
            tokens = torch.stack(
                [self._feature(batch, modality, task) for modality in self.modalities],
                dim=1,
            )
            attended, _ = self.attention[task](tokens, tokens, tokens)
            contextualized = self.norms[task](tokens + attended)
            interactions = [
                contextualized[:, index] * contextualized[:, other]
                for index in range(len(self.modalities))
                for other in range(index + 1, len(self.modalities))
            ]
            fused = torch.cat([*contextualized.unbind(1), *interactions], dim=1)
            representation = self.fusion_heads[task](fused)
            delta = self.delta_heads[task](representation)
            if self.reliability_gate:
                reliability = self._reliability(batch, task_index)
                gate_input = torch.cat((representation, reliability), dim=1)
            else:
                gate_input = representation
            gate = torch.sigmoid(self.gate_heads[task](gate_input))
            deltas.append(delta)
            gates.append(gate)
            effective.append(gate * delta)
        delta = torch.cat(deltas, dim=1)
        gate = torch.cat(gates, dim=1)
        effective_delta = torch.cat(effective, dim=1)
        base_logits = batch.inputs["audio_logits"][:, 0].float()
        preds = base_logits + effective_delta if self.audio_anchor else effective_delta
        return ModelOutput(
            preds=preds,
            aux={
                "base_logits": base_logits,
                "delta": delta,
                "gate": gate,
                "effective_delta": effective_delta,
            },
        )


@MODELS.register("carewsm_disease_specific_audio_anchored_fusion")
def carewsm_disease_specific_audio_anchored_fusion(
    context: Any | None = None, **params: Any
) -> DiseaseSpecificAudioAnchoredFusion:
    del context
    return DiseaseSpecificAudioAnchoredFusion(**params)
