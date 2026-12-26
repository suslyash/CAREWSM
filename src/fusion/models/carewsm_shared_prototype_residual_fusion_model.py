"""Corpus-task prototype residuals with configurable parameter sharing."""

from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel
from torch import nn

from common.carewsm_split_metadata import CORPORA, TARGETS


class CAREWSMSharedPrototypeResidualFusionModel(BaseModel):
    """Learn a residual over fixed prototype scores and an audio anchor."""

    def __init__(
        self, anchor_modality: str, prototype_modalities: list[str], fusion_mode: str
    ) -> None:
        super().__init__()
        if fusion_mode not in (
            "independent",
            "shared",
            "shared_task",
            "shared_corpus",
            "shared_corpus_task",
            "cross_task",
            "shared_calibration",
            "shared_corpus_task_cross",
        ):
            raise ValueError(f"Unknown prototype fusion mode: {fusion_mode!r}")

        if not anchor_modality.isidentifier():
            raise ValueError("Invalid anchor modality identifier")

        if (
            not prototype_modalities
            or len(set(prototype_modalities)) != len(prototype_modalities)
            or any(not modality.isidentifier() for modality in prototype_modalities)
        ):
            raise ValueError(
                "Configure a nonempty list of distinct prototype modalities"
            )

        self.anchor_modality = anchor_modality
        self.prototype_modalities = tuple(prototype_modalities)
        self.cross_task = fusion_mode in ("cross_task", "shared_corpus_task_cross")
        width = len(prototype_modalities) * (2 if self.cross_task else 1)
        self.bias = nn.Parameter(torch.zeros(len(CORPORA), len(TARGETS)))
        self.prototype_weights: nn.Parameter | None = None
        self.w_shared: nn.Parameter | None = None
        self.w_corpus: nn.Parameter | None = None
        self.w_task: nn.Parameter | None = None
        self.alpha: nn.Parameter | None = None
        if fusion_mode in ("independent", "cross_task"):
            self.prototype_weights = nn.Parameter(
                torch.zeros(len(CORPORA), len(TARGETS), width)
            )
        else:
            self.w_shared = nn.Parameter(torch.zeros(width))

        if fusion_mode in (
            "shared_corpus",
            "shared_corpus_task",
            "shared_corpus_task_cross",
        ):
            self.w_corpus = nn.Parameter(torch.zeros(len(CORPORA), width))

        if fusion_mode in (
            "shared_task",
            "shared_corpus_task",
            "shared_corpus_task_cross",
        ):
            self.w_task = nn.Parameter(torch.zeros(len(TARGETS), width))

        if fusion_mode == "shared_calibration":
            self.alpha = nn.Parameter(torch.ones(len(CORPORA), len(TARGETS)))

    def fusion_weights(self) -> torch.Tensor:
        """Return weights [corpus, task, feature] before optional residual calibration."""
        if self.prototype_weights is not None:
            return self.prototype_weights

        assert self.w_shared is not None
        weights = self.w_shared.expand(len(CORPORA), len(TARGETS), -1)
        if self.w_corpus is not None:
            weights = weights + self.w_corpus[:, None, :]

        if self.w_task is not None:
            weights = weights + self.w_task[None, :, :]

        return weights

    def forward(self, batch: Batch) -> ModelOutput:
        """Add the selected corpus-task residual to the unchanged audio anchor."""
        anchor_key = f"{self.anchor_modality}_logits"
        anchor = batch.inputs.get(anchor_key)
        if (
            anchor is None
            or anchor.ndim != 2
            or anchor.shape[1] != len(TARGETS)
            or not anchor.is_floating_point()
        ):
            raise ValueError(
                f"Expected floating-point {anchor_key} [batch, {len(TARGETS)}]"
            )

        base_logits = anchor.float()
        corpus_ids = batch.inputs.get("corpus_id")
        if (
            corpus_ids is None
            or corpus_ids.shape != (base_logits.shape[0],)
            or corpus_ids.dtype != torch.long
        ):
            raise ValueError("Expected corpus_id [batch] as torch.long")

        if ((corpus_ids < 0) | (corpus_ids >= len(CORPORA))).any():
            raise ValueError("corpus_id must be 0 (CARE) or 1 (WSM)")

        modality_scores = []
        for modality in self.prototype_modalities:
            key = f"{modality}_prototype_scores"
            scores = batch.inputs.get(key)
            if (
                scores is None
                or scores.shape != base_logits.shape
                or not scores.is_floating_point()
            ):
                raise ValueError(
                    f"Expected floating-point {key} with shape {tuple(base_logits.shape)}"
                )

            modality_scores.append(scores.float())

        scores = torch.stack(modality_scores, dim=-1)
        if not (torch.isfinite(base_logits).all() & torch.isfinite(scores).all()):
            raise ValueError("Expected finite anchor logits and prototype scores")

        if self.cross_task:
            scores = torch.cat((scores, scores.flip(dims=(1,))), dim=-1)

        prototype_delta = (scores * self.fusion_weights()[corpus_ids]).sum(dim=-1)
        if self.alpha is not None:
            prototype_delta = self.alpha[corpus_ids] * prototype_delta

        delta = self.bias[corpus_ids] + prototype_delta
        aux = {"base_logits": base_logits, "delta": delta}
        if self.w_task is not None:
            aux["task_weight_l2"] = self.w_task.float().square().sum()

        if self.w_corpus is not None:
            aux["corpus_weight_l2"] = self.w_corpus.float().square().sum()

        return ModelOutput(preds=base_logits + delta, aux=aux)


@MODELS.register("carewsm_shared_prototype_residual_fusion_model")
def carewsm_shared_prototype_residual_fusion_model(
    context: Any | None = None, **params: Any
) -> CAREWSMSharedPrototypeResidualFusionModel:
    """Build the configured prototype fusion mode."""
    return CAREWSMSharedPrototypeResidualFusionModel(**params)
