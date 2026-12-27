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

    def __init__(
        self,
        source_corpus: str | None = None,
        test_only: bool = False,
        corpus_averages: bool = False,
    ) -> None:
        self.source_corpus = source_corpus.lower() if source_corpus is not None else None
        self.test_only = test_only
        self.corpus_averages = corpus_averages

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

        splits = ("test",) if self.test_only else ("val", "test")
        for split in splits:
            corpora = CORPORA
            if self.source_corpus is not None:
                if split == "val":
                    corpora = (self.source_corpus,)
                else:
                    corpora = tuple(
                        corpus for corpus in CORPORA if corpus != self.source_corpus
                    )

            if self.test_only or self.corpus_averages:
                for corpus in corpora:
                    for metric in METRICS:
                        values = [
                            logs[f"{split}_{corpus}/{task}/{metric}"] for task in TASKS
                        ]
                        derived[f"{split}_{corpus}/{metric}"] = sum(values) / len(values)

            for metric in METRICS:
                task_values = []

                for task in TASKS:
                    values = [
                        logs[f"{split}_{corpus}/{task}/{metric}"]
                        for corpus in corpora
                    ]
                    value = sum(values) / len(values)
                    derived[f"{split}_mean/{task}/{metric}"] = value
                    task_values.append(value)

                derived[f"{split}_mean/{metric}"] = (
                    sum(task_values) / len(task_values)
                )

        if not self.test_only and not math.isfinite(derived["val_mean/macro_recall"]):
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
    data = context.get("data.module") if context is not None else None
    return CAREWSMValidationMonitorCallback(
        source_corpus=getattr(data, "source_corpus", None),
        test_only=getattr(data, "test_only", False),
        corpus_averages=getattr(data, "evaluation_only", False),
    )
