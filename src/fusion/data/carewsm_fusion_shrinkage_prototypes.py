"""Blend participant-balanced local and global TRAIN means before cosine scoring."""

import math
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from common.carewsm_split_metadata import CORPORA, TARGETS
from fusion.data.carewsm_fusion_prototypes import (
    CAREWSMFusionPrototypes,
    PrototypeGroups,
    normalize_prototype_vector,
)

if TYPE_CHECKING:
    from fusion.data.carewsm_fusion_dataset import CAREWSMFusionDataset


class CAREWSMFusionShrinkagePrototypes(CAREWSMFusionPrototypes):
    """Cache full and LOPO mixtures of unnormalized local and global means."""

    def __init__(
        self,
        train_dataset: "CAREWSMFusionDataset",
        modalities: list[str],
        mode: str,
        fixed_lambda: float | None = None,
        tau: float | None = None,
        corpora: tuple[str, ...] = CORPORA,
    ) -> None:
        if mode not in ("fixed", "adaptive"):
            raise ValueError("prototype_shrinkage must be 'fixed' or 'adaptive'")

        if mode == "fixed" and (
            fixed_lambda is None
            or not math.isfinite(fixed_lambda)
            or not 0 <= fixed_lambda <= 1
            or tau is not None
        ):
            raise ValueError(
                "Fixed shrinkage requires a finite lambda in [0, 1] and no tau"
            )

        if mode == "adaptive" and (
            tau is None
            or not math.isfinite(tau)
            or tau <= 0
            or fixed_lambda is not None
        ):
            raise ValueError(
                "Adaptive shrinkage requires a positive finite tau and no lambda"
            )

        self.fixed_lambda = fixed_lambda
        self.tau = tau
        self.diagnostics: list[dict[str, str | int | float]] = []
        # Preserve the existing global fitter's first-observation reduction order.
        self.participant_order: dict[tuple[str, float], dict[tuple[str, str], None]] = (
            {}
        )
        for record in train_dataset.records:
            participant = (record["corpus"], record["participant_id"])
            for task in TARGETS:
                label = record["targets"][task]
                if label is not None:
                    self.participant_order.setdefault((task, label), {})[
                        participant
                    ] = None

        super().__init__(train_dataset, modalities, scope="corpus", corpora=corpora)
        del self.participant_order

    def coefficient(self, local_count: int) -> float:
        """Return the fixed coefficient or the adaptive one for a TRAIN count."""
        if self.fixed_lambda is not None:
            return self.fixed_lambda

        assert self.tau is not None
        return self.tau / (local_count + self.tau)

    def fit_groups(self, groups: PrototypeGroups) -> None:
        """Build global sums over participants and subtract from both sums for LOPO."""
        global_vectors: dict[
            tuple[str, str, float], dict[tuple[str, str], torch.Tensor]
        ] = {}
        for group, (vectors, _) in groups.items():
            _, modality, task, label = group
            global_vectors.setdefault((modality, task, label), {}).update(vectors)

        global_totals = {}
        for key, vectors in global_vectors.items():
            _, task, label = key
            ordered = [
                vectors[person] for person in self.participant_order[task, label]
            ]
            global_totals[key] = torch.stack(ordered).sum(dim=0), len(ordered)

        for group, (vectors, description) in groups.items():
            corpus, modality, task, label = group
            global_sum, global_count = global_totals[modality, task, label]
            local_sum = torch.stack(list(vectors.values())).sum(dim=0)
            local_count = len(vectors)
            local = local_sum / local_count
            global_mean = global_sum / global_count
            coefficient = self.coefficient(local_count)
            lopo_coefficient = self.coefficient(local_count - 1)
            mixed = (1 - coefficient) * local + coefficient * global_mean
            self.full[group] = normalize_prototype_vector(mixed, description)
            replacements = {}
            for participant, vector in vectors.items():
                local_loo = (local_sum - vector) / (local_count - 1)
                global_loo = (global_sum - vector) / (global_count - 1)
                blended = (
                    1 - lopo_coefficient
                ) * local_loo + lopo_coefficient * global_loo
                replacements[participant] = normalize_prototype_vector(
                    blended, f"{description} without {participant}"
                )

            self.leave_one_out[group] = replacements
            local_unit = normalize_prototype_vector(local, f"{description} local mean")
            global_unit = normalize_prototype_vector(
                global_mean, f"{description} global mean"
            )
            self.diagnostics.append(
                dict(
                    corpus=corpus,
                    modality=modality,
                    task=task,
                    label=int(label),
                    local_participants=local_count,
                    global_participants=global_count,
                    coefficient=coefficient,
                    lopo_coefficient=lopo_coefficient,
                    local_norm=local.norm().item(),
                    global_norm=global_mean.norm().item(),
                    cosine_local_global=F.cosine_similarity(
                        local_unit, global_unit, dim=0
                    ).item(),
                    cosine_shrinkage_local=F.cosine_similarity(
                        self.full[group], local_unit, dim=0
                    ).item(),
                    cosine_shrinkage_global=F.cosine_similarity(
                        self.full[group], global_unit, dim=0
                    ).item(),
                )
            )
