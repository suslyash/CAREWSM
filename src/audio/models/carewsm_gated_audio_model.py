"""Feature-family gating for independently pooled audio features."""

from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel
from torch import nn


class CAREWSMGatedAudioModel(BaseModel):
    """Feature-family gating over one static vector per recording."""

    def __init__(
        self,
        input_dim: int,
        family_dims: list[int],
        hidden_dim: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if sum(family_dims) != input_dim or not family_dims:
            raise ValueError("family_dims must sum to input_dim")

        self.family_dims = tuple(family_dims)
        self.normalizations = nn.ModuleList(nn.LayerNorm(dim) for dim in family_dims)
        self.projections = nn.ModuleList(
            nn.Linear(dim, hidden_dim) for dim in family_dims
        )
        self.gates = nn.ModuleList(nn.Linear(dim, hidden_dim) for dim in family_dims)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict(
            {
                task: nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                )
                for task in ("depression", "parkinson")
            }
        )

    def forward(self, batch: Batch) -> ModelOutput:
        values = batch.inputs["audio_features"].float()
        if values.ndim != 3 or values.shape[1] != 1:
            raise ValueError("audio_features must have shape [batch, 1, channels]")

        families = torch.split(values[:, 0, :], self.family_dims, dim=-1)
        fused = torch.zeros(
            values.shape[0],
            self.projections[0].out_features,
            device=values.device,
            dtype=values.dtype,
        )
        gates = []
        for family, normalization, projection, gate in zip(
            families, self.normalizations, self.projections, self.gates, strict=True
        ):
            normalized = normalization(family)
            projected = self.activation(projection(normalized))
            gate_values = torch.sigmoid(gate(normalized))
            fused = fused + gate_values * projected
            gates.append(gate_values)

        features = self.dropout(fused)
        depression_features = self.heads["depression"][:-1](features)
        parkinson_features = self.heads["parkinson"][:-1](features)
        logits = torch.cat(
            (
                self.heads["depression"][-1](depression_features),
                self.heads["parkinson"][-1](parkinson_features),
            ),
            dim=-1,
        )
        return ModelOutput(
            preds=logits,
            aux={
                "features": torch.cat(
                    [features, depression_features, parkinson_features],
                    dim=-1,
                ),
                "shared_features": features,
                "depression_features": depression_features,
                "pd_features": parkinson_features,
                "logits": logits,
                "family_gates": gates,
            },
        )


@MODELS.register("carewsm_gated_audio_model")
def carewsm_gated_audio_model(
    context: Any | None = None, **params: Any
) -> CAREWSMGatedAudioModel:
    """Build the gated model with the configured feature-family dimensions."""
    return CAREWSMGatedAudioModel(**params)
