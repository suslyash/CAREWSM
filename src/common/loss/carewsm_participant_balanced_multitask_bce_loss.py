"""Corpus-task BCE with TRAIN participant weights and fixed class weights."""

import logging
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


class CAREWSMParticipantBalancedMultitaskBCELoss(BaseLoss):
    """Average participant means in TRAIN and recording losses in evaluation.

    VAL and TEST use unit participant weights, with corpus-task and class weights
    still taken from TRAIN. Their evaluation loss therefore differs from the
    participant-balanced training objective.
    """

    def __init__(
        self,
        train_count: int,
        participant_class_counts: dict[tuple[str, str], dict[str, Counter[float]]],
        class_weighting: str = "record",
        weighted_tasks: Sequence[str] = TARGETS,
        residual_penalty: float = 0.0,
        source_corpus: str | None = None,
    ) -> None:
        if class_weighting not in ("record", "participant"):
            raise ValueError("class_weighting must be 'record' or 'participant'")

        if not set(weighted_tasks).issubset(TARGETS):
            raise ValueError(f"Unknown tasks for class weighting: {weighted_tasks}")

        if not math.isfinite(residual_penalty) or residual_penalty < 0:
            raise ValueError("residual_penalty must be finite and non-negative")

        shape = (len(CORPORA), len(TARGETS))
        training_corpora = CORPORA if source_corpus is None else (source_corpus,)
        group_count = len(training_corpora) * len(TARGETS)
        self.group_weights = torch.empty(shape, dtype=torch.float64)
        self.pos_weights = torch.ones(shape, dtype=torch.float64)
        self.residual_penalty = residual_penalty
        logger = logging.getLogger("chimera").getChild(__name__)
        for corpus in training_corpora:
            corpus_index = CORPORA.index(corpus)
            for task_index, task in enumerate(TARGETS):
                participants = participant_class_counts.get((corpus, task))
                if not participants:
                    raise ValueError(
                        f"TRAIN has no observed labels for {corpus} {task}"
                    )

                negative_count = 0
                positive_count = 0
                negative_mass = 0.0
                positive_mass = 0.0
                recordings_per_participant = []
                for labels in participants.values():
                    total = labels.total()
                    recordings_per_participant.append(total)
                    negative_count += labels[0.0]
                    positive_count += labels[1.0]
                    negative_mass += labels[0.0] / total
                    positive_mass += labels[1.0] / total

                observed_count = negative_count + positive_count
                participant_count = len(participants)
                self.group_weights[corpus_index, task_index] = train_count / (
                    group_count * observed_count
                )
                pos_weight = 1.0
                if task in weighted_tasks:
                    if not positive_count or not negative_count:
                        raise ValueError(
                            f"TRAIN requires both observed classes to weight {corpus} {task}"
                        )

                    if class_weighting == "record":
                        pos_weight = negative_count / positive_count
                    else:
                        pos_weight = negative_mass / positive_mass

                self.pos_weights[corpus_index, task_index] = pos_weight
                mean_recordings = observed_count / participant_count
                min_recordings = min(recordings_per_participant)
                max_recordings = max(recordings_per_participant)
                logger.info(
                    "TRAIN %s %s [%s]: observed=%d participants=%d negative=%d positive=%d "
                    "recordings_per_participant(min/mean/max)=%d/%.6g/%d pos_weight=%.6g "
                    "participant_weight(min/max)=%.6g/%.6g class_mass(negative/positive)=%.6g/%.6g",
                    corpus,
                    task,
                    class_weighting,
                    observed_count,
                    participant_count,
                    negative_count,
                    positive_count,
                    min_recordings,
                    mean_recordings,
                    max_recordings,
                    pos_weight,
                    mean_recordings / max_recordings,
                    mean_recordings / min_recordings,
                    negative_mass,
                    positive_mass,
                )

        if source_corpus is not None:
            source_index = CORPORA.index(source_corpus)
            self.group_weights[:] = self.group_weights[source_index].clone()
            self.pos_weights[:] = self.pos_weights[source_index].clone()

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

        participant_weights = batch.inputs.get("participant_weights")
        if (
            participant_weights is None
            or participant_weights.shape != logits.shape
            or not participant_weights.is_floating_point()
        ):
            raise ValueError(
                "Expected floating-point participant_weights matching logits"
            )

        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()

        observed_logits = logits[observed]
        if observed_logits.numel() == 0:
            return observed_logits.sum()

        participant_weights = participant_weights[observed].to(logits)
        if not (torch.isfinite(participant_weights) & (participant_weights > 0)).all():
            raise ValueError("Observed participant_weights must be finite and positive")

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

        return (group_weights * participant_weights * terms).sum() / batch_size


@LOSSES.register("carewsm_participant_balanced_multitask_bce_loss")
def carewsm_participant_balanced_multitask_bce_loss(
    context: Any | None = None, **params: Any
) -> CAREWSMParticipantBalancedMultitaskBCELoss:
    """Use the eligible TRAIN statistics prepared by the Fusion DataModule."""
    data = context.get("data.module") if context is not None else None
    counts = getattr(data, "participant_class_counts", None)
    if counts is None:
        raise ValueError(
            "Participant-balanced BCE requires data participant_balancing: true"
        )

    return CAREWSMParticipantBalancedMultitaskBCELoss(
        len(data.populations["train"]),
        counts,
        source_corpus=getattr(data, "source_corpus", None),
        **params,
    )
