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
    """Use the original per-fold positive weights for both tasks."""

    def __init__(
        self, depression_pos_weight: float, parkinson_pos_weight: float
    ) -> None:
        self.pos_weights = (depression_pos_weight, parkinson_pos_weight)
        if any(not math.isfinite(weight) or weight <= 0 for weight in self.pos_weights):
            raise ValueError(
                "Positive class weights must be finite and greater than zero"
            )

    def __call__(self, output: ModelOutput, batch: Batch) -> torch.Tensor:
        logits = output.preds
        observed = batch.masks["observed_targets"]
        weights = logits.new_tensor(self.pos_weights)
        losses = []
        for task in range(2):
            mask = observed[:, task]
            if mask.any():
                losses.append(
                    F.binary_cross_entropy_with_logits(
                        logits[mask, task],
                        batch.targets[mask, task].float(),
                        pos_weight=weights[task],
                    )
                )

        if not losses:
            return logits.sum() * 0.0

        return torch.stack(losses).mean()


@LOSSES.register("carewsm_weighted_multitask_bce_loss")
def carewsm_weighted_multitask_bce_loss(
    context: Any | None = None, **params: Any
) -> CAREWSMWeightedMultitaskBCELoss:
    """Build observed-label BCE using the configured TRAIN weights."""
    weighted_tasks = params.pop("weighted_tasks", [])
    weights = training_positive_weights(context, weighted_tasks)
    return CAREWSMWeightedMultitaskBCELoss(**weights, **params)
