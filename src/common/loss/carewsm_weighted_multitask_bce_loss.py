"""Weighted two-task binary cross-entropy over observed labels."""

import math
from typing import Any

import torch

from common.carewsm_split_metadata import training_positive_weights
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import LOSSES
from chimera_ml.core.types import ModelOutput
from chimera_ml.losses.base import BaseLoss
from torch.nn import functional as F


class CAREWSMWeightedMultitaskBCELoss(BaseLoss):
    """Weighted multitask BCE with optional residual regularization."""

    def __init__(
        self,
        depression_pos_weight: float,
        parkinson_pos_weight: float,
        residual_penalty: float = 0.0,
    ) -> None:
        self.pos_weights = (
            depression_pos_weight,
            parkinson_pos_weight,
        )

        if any(
            not math.isfinite(weight) or weight <= 0
            for weight in self.pos_weights
        ):
            raise ValueError(
                "Positive class weights must be finite "
                "and greater than zero"
            )

        if (
            not math.isfinite(residual_penalty)
            or residual_penalty < 0
        ):
            raise ValueError(
                "residual_penalty must be finite and non-negative"
            )

        self.residual_penalty = residual_penalty

    def __call__(
        self,
        output: ModelOutput,
        batch: Batch,
    ) -> torch.Tensor:

        logits = output.preds
        observed = batch.masks["observed_targets"]
        weights = logits.new_tensor(self.pos_weights)

        residual = None

        if self.residual_penalty > 0.0:
            base_logits = output.aux["base_logits"]

            residual = (
                logits.float() - base_logits.float()
            )

        losses = []

        for task in range(2):
            mask = observed[:, task]

            if not mask.any():
                continue

            task_loss = F.binary_cross_entropy_with_logits(
                logits[mask, task],
                batch.targets[mask, task].float(),
                pos_weight=weights[task],
            )

            if residual is not None:
                task_loss = (
                    task_loss
                    + self.residual_penalty
                    * residual[mask, task].square().mean()
                )

            losses.append(task_loss)

        if not losses:
            return logits.sum() * 0.0

        return torch.stack(losses).mean()


@LOSSES.register("carewsm_weighted_multitask_bce_loss")
def carewsm_weighted_multitask_bce_loss(
    context: Any | None = None,
    **params: Any,
) -> CAREWSMWeightedMultitaskBCELoss:
    """Build observed-label BCE using configured TRAIN weights."""

    weighted_tasks = params.pop("weighted_tasks", [])

    weights = training_positive_weights(
        context,
        weighted_tasks,
    )

    return CAREWSMWeightedMultitaskBCELoss(
        **weights,
        **params,
    )