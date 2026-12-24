"""Equal-weight corpus-task BCE with fixed sampling weights from TRAIN."""

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import LOSSES
from chimera_ml.core.types import ModelOutput
from chimera_ml.losses.base import BaseLoss
from torch.nn import functional as F

from common.carewsm_split_metadata import CORPORA, TARGETS


class CAREWSMCorpusAwareMultitaskBCELoss(BaseLoss):
    """Estimate the mean of four corpus-task objectives from a minibatch."""

    def __init__(
        self,
        train_records: Sequence[dict[str, Any]],
        class_weighting: str = "none",
        weighted_tasks: Sequence[str] = TARGETS,
        residual_penalty: float = 0.0,
    ) -> None:
        if class_weighting not in ("none", "global", "corpus"):
            raise ValueError("class_weighting must be 'none', 'global', or 'corpus'")

        if not set(weighted_tasks).issubset(TARGETS):
            raise ValueError(f"Unknown tasks for class weighting: {weighted_tasks}")

        if not math.isfinite(residual_penalty) or residual_penalty < 0:
            raise ValueError("residual_penalty must be finite and non-negative")

        class_counts: Counter[tuple[str, str, float]] = Counter()
        for record in train_records:
            corpus = record["corpus"]
            if corpus not in CORPORA:
                raise ValueError(
                    f"Unknown TRAIN corpus for class weighting: {corpus!r}"
                )

            for task in TARGETS:
                label = record["targets"][task]
                if label is None:
                    continue

                if label not in (0.0, 1.0):
                    raise ValueError(
                        f"Expected a binary TRAIN label for {corpus} {task}"
                    )

                class_counts[corpus, task, label] += 1

        group_count = len(CORPORA) * len(TARGETS)
        shape = (len(CORPORA), len(TARGETS))
        self.group_weights = torch.empty(shape, dtype=torch.float64)
        self.pos_weights = torch.ones(shape, dtype=torch.float64)
        for corpus_index, corpus in enumerate(CORPORA):
            for task_index, task in enumerate(TARGETS):
                positives = class_counts[corpus, task, 1.0]
                negatives = class_counts[corpus, task, 0.0]
                observed = positives + negatives
                if observed == 0:
                    raise ValueError(
                        f"TRAIN has no observed labels for {corpus} {task}"
                    )

                self.group_weights[corpus_index, task_index] = len(train_records) / (
                    group_count * observed
                )
                if class_weighting == "none" or task not in weighted_tasks:
                    continue

                description = f"{corpus} {task}"
                if class_weighting == "global":
                    positives = sum(class_counts[name, task, 1.0] for name in CORPORA)
                    negatives = sum(class_counts[name, task, 0.0] for name in CORPORA)
                    description = task

                if not positives or not negatives:
                    raise ValueError(
                        f"TRAIN requires both observed classes to weight {description}"
                    )

                self.pos_weights[corpus_index, task_index] = negatives / positives

        self.residual_penalty = residual_penalty

    def __call__(self, output: ModelOutput, batch: Batch) -> torch.Tensor:
        """Sum weighted observed terms and divide by the number of records."""
        logits = output.preds
        if logits.ndim != 2 or logits.shape[1] != len(TARGETS):
            raise ValueError(f"Expected logits [batch, {len(TARGETS)}]")

        if batch.targets is None or batch.targets.shape != logits.shape:
            raise ValueError("Expected targets with the same shape as logits")

        observed = (
            batch.masks.get("observed_targets") if batch.masks is not None else None
        )
        if (
            observed is None
            or observed.shape != logits.shape
            or observed.dtype != torch.bool
        ):
            raise ValueError("Expected a boolean observed_targets mask matching logits")

        batch_size = logits.shape[0]
        corpus_ids = batch.inputs.get("corpus_id")
        if (
            corpus_ids is None
            or corpus_ids.shape != (batch_size,)
            or corpus_ids.dtype != torch.long
        ):
            raise ValueError("Expected corpus_id [batch] as torch.long")

        if ((corpus_ids < 0) | (corpus_ids >= len(CORPORA))).any():
            raise ValueError("corpus_id must be 0 (CARE) or 1 (WSM)")

        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()

        observed_logits = logits[observed]
        if observed_logits.numel() == 0:
            return observed_logits.sum()

        group_weights = self.group_weights.to(logits)[corpus_ids][observed]
        pos_weights = self.pos_weights.to(logits)[corpus_ids][observed]
        terms = F.binary_cross_entropy_with_logits(
            observed_logits,
            batch.targets[observed].to(logits),
            pos_weight=pos_weights,
            reduction="none",
        )
        if self.residual_penalty > 0:
            base_logits = (
                output.aux.get("base_logits") if output.aux is not None else None
            )
            if base_logits is None or base_logits.shape != logits.shape:
                raise ValueError(
                    "Residual penalty requires base_logits matching logits"
                )

            residual = observed_logits.float() - base_logits[observed].float()
            terms = terms + self.residual_penalty * residual.square()

        return (group_weights * terms).sum() / batch_size


@LOSSES.register("carewsm_corpus_aware_multitask_bce_loss")
def carewsm_corpus_aware_multitask_bce_loss(
    context: Any | None = None, **params: Any
) -> CAREWSMCorpusAwareMultitaskBCELoss:
    """Build the loss from eligible TRAIN records in the Chimera-ML context."""
    data = context.get("data.module") if context is not None else None
    populations = getattr(data, "populations", None)
    if populations is None or "train" not in populations:
        raise ValueError("Corpus-aware BCE requires the configured TRAIN population")

    return CAREWSMCorpusAwareMultitaskBCELoss(populations["train"], **params)
