"""Masked six-metric classification metric for CAREWSM."""

from __future__ import annotations

from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.types import ModelOutput

from chimera_ml.core.registry import METRICS
from chimera_ml.metrics.base import BaseMetric

_TASKS = (("depression", 0), ("parkinson", 1))
_METRICS = (
    "macro_f1",
    "weighted_f1",
    "macro_recall",
    "weighted_recall",
    "patient_recall",
    "healthy_recall",
)


class CAREWSMMaskedMultitaskClassificationMetric(BaseMetric):
    """Compute masked six-metric classification results for one loader."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._predictions: list[torch.Tensor] = []
        self._targets: list[torch.Tensor] = []
        self._observed: list[torch.Tensor] = []

    def update(self, output: ModelOutput, batch: Batch) -> None:
        observed = batch.masks["observed_targets"]
        self._predictions.append((output.preds > 0).detach().cpu())
        self._targets.append(batch.targets.detach().cpu())
        self._observed.append(observed.detach().cpu().bool())

    def compute(self) -> dict[str, float]:
        result = {
            f"{task}/{metric}": float("nan")
            for task, _ in _TASKS
            for metric in _METRICS
        }
        if not self._predictions:
            return result

        predictions = torch.cat(self._predictions)
        targets = torch.cat(self._targets)
        observed = torch.cat(self._observed)
        for task, index in _TASKS:
            mask = observed[:, index]
            predicted_positive = predictions[mask, index]
            patient = targets[mask, index] == 1
            healthy = targets[mask, index] == 0
            positive_support = int(patient.sum())
            negative_support = int(healthy.sum())
            if not positive_support or not negative_support:
                continue

            true_positive = int((predicted_positive & patient).sum())
            true_negative = int((~predicted_positive & healthy).sum())
            errors = int(
                (predicted_positive & healthy).sum()
                + (~predicted_positive & patient).sum()
            )
            count = positive_support + negative_support
            patient_recall = true_positive / positive_support
            healthy_recall = true_negative / negative_support
            patient_f1 = 2 * true_positive / max(2 * true_positive + errors, 1)
            healthy_f1 = 2 * true_negative / max(2 * true_negative + errors, 1)
            result[f"{task}/macro_f1"] = (patient_f1 + healthy_f1) / 2
            result[f"{task}/weighted_f1"] = (
                patient_f1 * positive_support + healthy_f1 * negative_support
            ) / count
            result[f"{task}/macro_recall"] = (patient_recall + healthy_recall) / 2
            result[f"{task}/weighted_recall"] = (
                patient_recall * positive_support + healthy_recall * negative_support
            ) / count
            result[f"{task}/patient_recall"] = patient_recall
            result[f"{task}/healthy_recall"] = healthy_recall

        return result


@METRICS.register("carewsm_masked_multitask_classification_metric")
def carewsm_masked_multitask_classification_metric(
    context: Any | None = None,
    **params: Any,
) -> CAREWSMMaskedMultitaskClassificationMetric:
    """Build the six-metric masked disease classifier accumulator."""
    return CAREWSMMaskedMultitaskClassificationMetric()
