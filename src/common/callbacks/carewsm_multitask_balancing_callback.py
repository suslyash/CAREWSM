"""Validation feedback and diagnostics for multitask balancing."""

from __future__ import annotations

import math
from typing import Any

from chimera_ml.callbacks.base import BaseCallback
from chimera_ml.core.registry import CALLBACKS


class CAREWSMMultitaskBalancingCallback(BaseCallback):
    """Bind gradient losses and update Progress/RA-STCH from validation only."""

    def balancing_loss(self, trainer: Any) -> Any:
        loss = getattr(trainer, "loss_fn", None)
        if loss is None or not hasattr(loss, "method"):
            raise TypeError(
                "carewsm_multitask_balancing_callback requires the multitask balancing loss"
            )

        return loss

    def on_fit_start(self, trainer: Any) -> None:
        loss = self.balancing_loss(trainer)
        model = getattr(trainer, "model", None)
        if model is None or not hasattr(loss, "bind_model"):
            raise TypeError("Multitask balancing loss requires trainer.model")

        loss.bind_model(model)
        if not all(loss.ownership_counts.values()):
            raise ValueError(f"empty MTL parameter group: {loss.ownership_counts}")

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        del epoch
        self.balancing_loss(trainer).reset_epoch_diagnostics()

    @staticmethod
    def mean_validation_recall(logs: dict[str, float], task: str) -> float:
        names = (
            f"val_care/{task}/macro_recall",
            f"val_wsm/{task}/macro_recall",
        )
        values = [logs.get(name) for name in names]
        if any(value is None or not math.isfinite(float(value)) for value in values):
            raise KeyError(
                "two-corpus validation Macro Recall is unavailable: " + ", ".join(names)
            )

        return sum(float(value) for value in values) / len(values)

    def on_epoch_end(self, trainer: Any, epoch: int, logs: dict[str, float]) -> None:
        loss = self.balancing_loss(trainer)
        logs.update(loss.epoch_diagnostics())
        if loss.method in {"progress", "ra_stch"}:
            depression = self.mean_validation_recall(logs, "depression")
            parkinson = self.mean_validation_recall(logs, "parkinson")
            loss.update_controller(depression, parkinson)
            logs["mtl/controller_weight_depression"] = float(loss.weights[0])
            logs["mtl/controller_weight_parkinson"] = float(loss.weights[1])
            logs["mtl/validation_feedback_depression"] = depression
            logs["mtl/validation_feedback_parkinson"] = parkinson

        logger = getattr(trainer, "mlflow_logger", None)
        if logger is not None:
            logger.log_metrics(
                {
                    key: value
                    for key, value in logs.items()
                    if key.startswith("mtl/") and math.isfinite(float(value))
                },
                step=epoch,
            )


@CALLBACKS.register("carewsm_multitask_balancing_callback")
def carewsm_multitask_balancing_callback(
    context: Any | None = None, **params: Any
) -> CAREWSMMultitaskBalancingCallback:
    """Build the validation feedback callback for multitask balancing."""
    return CAREWSMMultitaskBalancingCallback()
