"""Fit robust centers and their strict leave-one-participant-out replacements."""

import math
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from fusion.data.carewsm_fusion_prototypes import (
    CAREWSMFusionPrototypes,
    PrototypeGroup,
    normalize_prototype_vector,
)

if TYPE_CHECKING:
    from fusion.data.carewsm_fusion_dataset import CAREWSMFusionDataset

ESTIMATORS = (
    "mean",
    "spherical_mean",
    "geometric_median",
    "trimmed_mean",
    "huber",
    "spherical_huber",
)
HUBER_ESTIMATORS = ("huber", "spherical_huber")
MAX_ITERATIONS = 100
TOLERANCE = 1e-6


def huber_objective(distances: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Sum radial Huber losses without evaluating an overflowing quadratic tail."""
    quadratic = distances.clamp(max=delta)
    return (0.5 * quadratic.square() + delta * (distances - quadratic)).sum()


def robust_center(
    vectors: torch.Tensor, estimator: str, trim_fraction: float, multiplier: float
) -> tuple[torch.Tensor, int, dict[str, float | str], torch.Tensor | None]:
    """Estimate a center from only the participants supplied by the caller."""
    vectors = vectors.double()
    if estimator in ("spherical_mean", "spherical_huber"):
        norms = vectors.norm(dim=1, keepdim=True)
        if not (torch.isfinite(norms) & (norms > 0)).all():
            raise ValueError(
                "Spherical estimation requires finite, nonzero participant vectors"
            )

        vectors = vectors / norms

    center = vectors.mean(dim=0)
    if estimator == "spherical_mean":
        return center, 0, {}, None

    distances = (vectors - center).norm(dim=1)
    if estimator == "trimmed_mean":
        keep = len(vectors) - math.floor(trim_fraction * len(vectors))
        indices = distances.argsort(stable=True)[:keep]
        return vectors[indices].mean(dim=0), 0, {}, None

    if estimator == "geometric_median":
        for iteration in range(1, MAX_ITERATIONS + 1):
            nonzero = distances > 0
            remaining = vectors[nonzero]
            coincident = len(vectors) - len(remaining)
            if coincident:
                direction = ((remaining - center) / distances[nonzero, None]).sum(dim=0)
                direction_norm = direction.norm()
                if direction_norm <= coincident:
                    return center, iteration, {}, None

            weights = distances[nonzero].reciprocal()
            updated = (weights @ remaining) / weights.sum()
            if coincident:
                updated = updated.lerp(center, coincident / direction_norm)

            if (updated - center).norm() <= TOLERANCE:
                return updated, iteration, {}, None

            center = updated
            distances = (vectors - center).norm(dim=1)

        raise ValueError(
            f"Weiszfeld geometric median did not converge within {MAX_ITERATIONS} iterations"
        )

    if estimator not in HUBER_ESTIMATORS:
        raise ValueError(f"No iterative or trimmed center for {estimator!r}")

    scale = distances.quantile(0.5)
    scale_source = "median"
    if scale == 0:
        positive = distances[distances > 0]
        if len(positive) == 0:
            return (
                vectors[0],
                0,
                dict(scale=0.0, delta=0.0, scale_source="identical"),
                torch.ones_like(distances),
            )

        scale = positive.quantile(0.5)
        scale_source = "positive_median"

    delta = scale * multiplier
    if not torch.isfinite(delta) or delta <= 0:
        raise ValueError("Huber requires a positive finite threshold")

    objective = huber_objective(distances, delta)
    initial_objective = objective.item()
    epsilon = 64 * torch.finfo(vectors.dtype).eps
    weights = delta / distances.clamp_min(delta)
    for iteration in range(1, MAX_ITERATIONS + 1):
        updated = (weights @ vectors) / weights.sum()
        distances = (vectors - updated).norm(dim=1)
        updated_objective = huber_objective(distances, delta)
        if not torch.isfinite(
            updated_objective
        ) or updated_objective > objective + epsilon * objective.abs().clamp_min(1):
            raise ValueError("Huber IRLS objective increased or became non-finite")

        magnitude = torch.maximum(center.norm(), updated.norm())
        converged = (updated - center).norm() <= TOLERANCE * magnitude
        weights = delta / distances.clamp_min(delta)
        if converged:
            diagnostics = dict(
                scale=scale.item(),
                delta=delta.item(),
                scale_source=scale_source,
                initial_objective=initial_objective,
                final_objective=updated_objective.item(),
            )
            return updated, iteration, diagnostics, weights

        center = updated
        objective = updated_objective

    raise ValueError(f"Huber IRLS did not converge within {MAX_ITERATIONS} iterations")


class CAREWSMFusionRobustPrototypes(CAREWSMFusionPrototypes):
    """Reuse the legacy participant vectors and refit each affected TRAIN group."""

    def __init__(
        self,
        train_dataset: "CAREWSMFusionDataset",
        modalities: list[str],
        estimator: str,
        trim_fraction: float | None = None,
        huber_multiplier: float | None = None,
    ) -> None:
        if estimator not in ESTIMATORS:
            raise ValueError(f"Unknown prototype_estimator: {estimator!r}")

        if estimator == "trimmed_mean":
            if (
                trim_fraction is None
                or not math.isfinite(trim_fraction)
                or not 0 <= trim_fraction < 1
            ):
                raise ValueError(
                    "Trimmed mean requires prototype_trim_fraction in [0, 1)"
                )
        elif trim_fraction is not None:
            raise ValueError("prototype_trim_fraction requires trimmed_mean")

        if estimator in HUBER_ESTIMATORS:
            if (
                huber_multiplier is None
                or not math.isfinite(huber_multiplier)
                or huber_multiplier <= 0
            ):
                raise ValueError(
                    "Huber requires a positive finite prototype_huber_multiplier"
                )
        elif huber_multiplier is not None:
            raise ValueError("prototype_huber_multiplier requires a Huber estimator")

        self.estimator = estimator
        self.trim_fraction = 0.0 if trim_fraction is None else trim_fraction
        self.huber_multiplier = 1.0 if huber_multiplier is None else huber_multiplier
        self.diagnostics: list[dict[str, str | int | float]] = []
        self.huber_weights: list[dict[str, str | int | float]] = []
        super().__init__(train_dataset, modalities, scope="corpus")

    def fit_group(
        self,
        group: PrototypeGroup,
        contributions: dict[tuple[str, str], torch.Tensor],
        description: str,
    ) -> tuple[float, float]:
        """Cache the full estimate and equivalent independent LOPO refits."""
        vectors = torch.stack(list(contributions.values()))
        mean = vectors.mean(dim=0)
        weights = None
        stats = {}
        iterations = 0
        lopo_max_iterations = 0
        if self.estimator == "mean":
            center = mean
            full_seconds, lopo_seconds = super().fit_group(
                group, contributions, description
            )
        else:
            start = perf_counter()
            try:
                center, iterations, stats, weights = robust_center(
                    vectors, self.estimator, self.trim_fraction, self.huber_multiplier
                )
                self.full[group] = normalize_prototype_vector(
                    center.to(vectors), description
                )
            except ValueError as exc:
                raise ValueError(f"{description} ({self.estimator}): {exc}") from exc

            full_seconds = perf_counter() - start
            start = perf_counter()
            replacements = {}
            for index, participant in enumerate(contributions):
                remaining = torch.cat((vectors[:index], vectors[index + 1 :]))
                try:
                    replacement, steps, _, _ = robust_center(
                        remaining,
                        self.estimator,
                        self.trim_fraction,
                        self.huber_multiplier,
                    )
                    replacements[participant] = normalize_prototype_vector(
                        replacement.to(vectors), f"{description} without {participant}"
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"{description} ({self.estimator}) without {participant}: {exc}"
                    ) from exc

                lopo_max_iterations = max(lopo_max_iterations, steps)

            self.leave_one_out[group] = replacements
            lopo_seconds = perf_counter() - start

        corpus, modality, task, label = group
        identity = dict(
            corpus=corpus,
            modality=modality,
            task=task,
            label=int(label),
            estimator=self.estimator,
        )
        row = (
            identity
            | dict(
                participants=len(vectors),
                iterations=iterations,
                lopo_max_iterations=lopo_max_iterations,
                full_seconds=full_seconds,
                lopo_seconds=lopo_seconds,
                convergence="converged",
                mean_norm=mean.norm().item(),
                robust_norm=center.norm().item(),
                cosine_to_mean=F.cosine_similarity(
                    mean.double(), center.double(), dim=0
                ).item(),
                distance_to_mean=(mean - center).norm().item(),
            )
            | stats
        )
        if weights is not None:
            row.update(
                min_weight=weights.min().item(),
                max_weight=weights.max().item(),
                mean_weight=weights.mean().item(),
                median_weight=weights.quantile(0.5).item(),
                std_weight=weights.std(unbiased=False).item(),
                below_1=int((weights < 1.0).sum()),
                below_05=int((weights < 0.5).sum()),
                below_01=int((weights < 0.1).sum()),
                effective_sample_size=(
                    weights.sum().square() / weights.square().sum()
                ).item(),
            )
            for (_, person), weight in zip(
                contributions, weights.tolist(), strict=True
            ):
                self.huber_weights.append(
                    identity | dict(participant_id=person, weight=weight)
                )

        self.diagnostics.append(row)
        return full_seconds, lopo_seconds
