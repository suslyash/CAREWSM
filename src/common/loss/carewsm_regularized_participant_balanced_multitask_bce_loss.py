"""Participant-balanced BCE with selective L2 on fusion weight offsets."""

import math
from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import LOSSES
from chimera_ml.core.types import ModelOutput
from chimera_ml.losses.base import BaseLoss

from common.loss.carewsm_participant_balanced_multitask_bce_loss import (
    CAREWSMParticipantBalancedMultitaskBCELoss,
    carewsm_participant_balanced_multitask_bce_loss,
)


class CAREWSMRegularizedParticipantBalancedMultitaskBCELoss(BaseLoss):
    """Add selected fusion weight norms to the existing BCE."""

    def __init__(
        self,
        base_loss: CAREWSMParticipantBalancedMultitaskBCELoss,
        lambda_task: float = 0.0,
        lambda_corpus: float = 0.0,
        lambda_cross: float = 0.0,
    ) -> None:
        self.base_loss = base_loss
        self.penalties = (
            ("task_weight_l2", lambda_task),
            ("corpus_weight_l2", lambda_corpus),
            ("cross_weight_l2", lambda_cross),
        )
        if any(not math.isfinite(value) or value < 0 for _, value in self.penalties):
            raise ValueError(
                "lambda_task, lambda_corpus and lambda_cross must be finite and non-negative"
            )

    def __call__(self, output: ModelOutput, batch: Batch) -> torch.Tensor:
        """Apply configured penalties to the corresponding scalar squared norms."""
        loss = self.base_loss(output, batch)
        for key, coefficient in self.penalties:
            if coefficient == 0:
                continue

            squared_norm = output.aux.get(key) if output.aux is not None else None
            if squared_norm is None or squared_norm.ndim != 0:
                raise ValueError(
                    f"Selective L2 requires a scalar {key} in ModelOutput.aux"
                )

            loss = loss + coefficient * squared_norm

        return loss


@LOSSES.register("carewsm_regularized_participant_balanced_multitask_bce_loss")
def carewsm_regularized_participant_balanced_multitask_bce_loss(
    context: Any | None = None,
    lambda_task: float = 0.0,
    lambda_corpus: float = 0.0,
    lambda_cross: float = 0.0,
    **params: Any,
) -> CAREWSMRegularizedParticipantBalancedMultitaskBCELoss:
    """Build the existing BCE and add the configured selective L2 terms."""
    base_loss = carewsm_participant_balanced_multitask_bce_loss(context, **params)
    return CAREWSMRegularizedParticipantBalancedMultitaskBCELoss(
        base_loss,
        lambda_task=lambda_task,
        lambda_corpus=lambda_corpus,
        lambda_cross=lambda_cross,
    )
