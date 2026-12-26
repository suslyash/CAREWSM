"""Fit spherical class prototypes and recompute affected clusters for TRAIN LOPO."""

import math
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from fusion.data.carewsm_fusion_prototypes import (
    CAREWSMFusionPrototypes,
    PrototypeGroup,
)

if TYPE_CHECKING:
    from fusion.data.carewsm_fusion_dataset import CAREWSMFusionDataset


def spherical_kmeans(
    vectors: torch.Tensor, count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cluster unit participant vectors with seeded farthest-first initialization."""
    if len(vectors) < count:
        raise ValueError(f"K={count} requires at least {count} remaining participants")

    generator = torch.Generator().manual_seed(5)
    first = torch.randint(len(vectors), (), generator=generator).item()
    selected = [first]
    nearest = vectors @ vectors[first]
    for _ in range(1, count):
        candidate = nearest.argmin().item()
        if 1 - nearest[candidate] <= torch.finfo(vectors.dtype).eps:
            raise ValueError(
                f"K={count} requires at least {count} distinct valid directions"
            )

        selected.append(candidate)
        nearest = torch.maximum(nearest, vectors @ vectors[candidate])

    centers = vectors[selected]
    previous = None
    for _ in range(300):
        labels = (vectors @ centers.T).argmax(dim=1)
        if previous is not None and torch.equal(previous, labels):
            return centers, labels

        membership = labels == torch.arange(count)[:, None]
        sizes = membership.sum(dim=1)
        if (sizes == 0).any():
            raise ValueError(
                f"Spherical K-Means produced an empty cluster for K={count}"
            )

        means = (membership.to(vectors) @ vectors) / sizes[:, None]
        norms = means.norm(dim=1, keepdim=True)
        if (norms == 0).any() or not torch.isfinite(norms).all():
            raise ValueError(
                f"Spherical K-Means produced a zero or invalid center for K={count}"
            )

        centers = means / norms
        if (torch.pdist(centers) == 0).any():
            raise ValueError(
                f"Spherical K-Means produced duplicate centers for K={count}"
            )

        previous = labels

    raise ValueError(f"Spherical K-Means did not converge for K={count}")


class CAREWSMFusionMultiPrototypes(CAREWSMFusionPrototypes):
    """Cache full and independently reclustered class prototypes for each fold."""

    def __init__(
        self,
        train_dataset: "CAREWSMFusionDataset",
        modalities: list[str],
        num_prototypes: int,
        reduction: str = "max",
        temperature: float = 0.1,
    ) -> None:
        if type(num_prototypes) is not int or num_prototypes not in (1, 2, 3):
            raise ValueError("num_prototypes must be 1, 2 or 3")

        if reduction not in ("max", "smooth_max"):
            raise ValueError("prototype_reduction must be 'max' or 'smooth_max'")

        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("prototype_temperature must be finite and positive")

        self.num_prototypes = num_prototypes
        self.reduction = reduction
        self.temperature = temperature
        self.diagnostics: list[dict[str, str | int | float]] = []
        super().__init__(train_dataset, modalities, scope="corpus")

    def fit_group(
        self,
        group: PrototypeGroup,
        contributions: dict[tuple[str, str], torch.Tensor],
        description: str,
    ) -> tuple[float, float]:
        """Refit affected groups on matrices that exclude the participant."""
        vectors = torch.stack(list(contributions.values()))
        count = self.num_prototypes
        if count == 1:
            full_seconds, lopo_seconds = super().fit_group(
                group, contributions, description
            )
            centers = self.full[group].unsqueeze(0)
            labels = torch.zeros(len(vectors), dtype=torch.long)
        else:
            if len(vectors) <= count:
                raise ValueError(
                    f"{description}: need at least {count + 1} participants for LOPO"
                )

            start = perf_counter()
            try:
                centers, labels = spherical_kmeans(vectors, count)
            except ValueError as exc:
                raise ValueError(f"{description}: {exc}") from exc

            full_seconds = perf_counter() - start
            self.full[group] = centers
            replacements = {}
            start = perf_counter()
            for index, participant in enumerate(contributions):
                remaining = torch.cat((vectors[:index], vectors[index + 1 :]))
                try:
                    replacements[participant], _ = spherical_kmeans(remaining, count)
                except ValueError as exc:
                    raise ValueError(
                        f"{description}, excluding {participant}: {exc}"
                    ) from exc

            self.leave_one_out[group] = replacements
            lopo_seconds = perf_counter() - start

        corpus, modality, task, label = group
        sizes = labels.bincount(minlength=count)
        center_cosines = centers @ centers.T
        for index, center in enumerate(centers):
            cluster = vectors[labels == index]
            row = dict(
                corpus=corpus,
                modality=modality,
                task=task,
                label=int(label),
                k=count,
                participants=len(vectors),
                cluster=index,
                cluster_size=len(cluster),
                min_cluster_size=int(sizes.min()),
                max_cluster_size=int(sizes.max()),
                mean_within_cosine=(cluster @ center).mean().item(),
                full_seconds=full_seconds,
                lopo_seconds=lopo_seconds,
            )
            for other in range(count):
                row[f"cosine_to_cluster_{other}"] = center_cosines[index, other].item()

            self.diagnostics.append(row)

        return full_seconds, lopo_seconds

    def similarity(
        self, vector: torch.Tensor, prototype: torch.Tensor, description: str
    ) -> torch.Tensor:
        """Reduce class-wise cosine scores without changing their output shape."""
        if self.num_prototypes == 1:
            return super().similarity(vector, prototype, description)

        if prototype.shape != (self.num_prototypes, vector.numel()):
            raise ValueError(
                f"Incompatible multi-prototype dimensions for {description}"
            )

        scores = F.cosine_similarity(vector, prototype, dim=-1)
        maximum = scores.max()
        if self.reduction == "max":
            return maximum

        centered = (scores - maximum) / self.temperature
        return maximum + self.temperature * (
            centered.logsumexp(dim=0) - math.log(self.num_prototypes)
        )
