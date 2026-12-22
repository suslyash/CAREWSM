"""Aggregate classification metrics across corpora and tasks."""

import math
from typing import Any

from chimera_ml.callbacks.base import BaseCallback
from chimera_ml.core.registry import CALLBACKS


METRICS = (
    "macro_f1",
    "weighted_f1",
    "macro_recall",
    "weighted_recall",
    "patient_recall",
    "healthy_recall",
)

TASKS = ("depression", "parkinson")
CORPORA = ("care", "wsm")


class CAREWSMValidationMonitorCallback(BaseCallback):
    """Aggregate and log corpus and task metrics."""

    def on_epoch_end(
        self,
        trainer: Any,
        epoch: int,
        logs: dict[str, float],
    ) -> None:
        for key in list(logs):
            if key.startswith("val_test_"):
                normalized_key = key.removeprefix("val_")
                logs[normalized_key] = logs.pop(key)

        derived = {}

        for split in ("val", "test"):
            for metric in METRICS:
                task_values = []

                for task in TASKS:
                    values = [
                        logs[f"{split}_{corpus}/{task}/{metric}"]
                        for corpus in CORPORA
                    ]
                    value = sum(values) / len(values)
                    derived[f"{split}_mean/{task}/{metric}"] = value
                    task_values.append(value)

                derived[f"{split}_mean/{metric}"] = (
                    sum(task_values) / len(task_values)
                )

        if not math.isfinite(derived["val_mean/macro_recall"]):
            raise ValueError("Validation mean macro recall is not finite")

        logs.update(derived)

        if trainer.mlflow_logger is not None:
            trainer.mlflow_logger.log_metrics(
                {
                    key: value
                    for key, value in derived.items()
                    if math.isfinite(value)
                },
                step=epoch,
            )

        self._info(
            trainer,
            " | ".join(
                f"{key}={value:.4f}"
                for key, value in derived.items()
            ),
        )


@CALLBACKS.register("carewsm_validation_monitor_callback")
def carewsm_validation_monitor_callback(
    context: Any | None = None,
    **params: Any,
) -> CAREWSMValidationMonitorCallback:
    """Build the corpus and task metric aggregator."""
    return CAREWSMValidationMonitorCallback()