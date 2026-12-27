"""Fit participant-balanced disease prototypes on eligible TRAIN recordings."""

from itertools import product
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.nn import functional as F

from common.carewsm_split_metadata import CORPORA, TARGETS

if TYPE_CHECKING:
    from fusion.data.carewsm_fusion_dataset import CAREWSMFusionDataset


type PrototypeGroup = tuple[str, str, float] | tuple[str, str, str, float]
type PrototypeContributions = dict[tuple[str, str], torch.Tensor]
type PrototypeGroups = dict[PrototypeGroup, tuple[PrototypeContributions, str]]
TASK_FEATURE_KEYS = {
    "depression": "depression_features",
    "parkinson": "pd_features",
}


def normalize_prototype_vector(vector: torch.Tensor, description: str) -> torch.Tensor:
    """Normalize a vector and reject undefined cosine directions."""
    norm = torch.linalg.vector_norm(vector)
    if not torch.isfinite(norm) or norm == 0:
        raise ValueError(f"Expected a finite nonzero vector for {description}")

    return vector / norm


def prototype_record_vector(features: torch.Tensor, description: str) -> torch.Tensor:
    """Read the single saved embedding for a recording as a float32 unit vector."""
    if features.ndim != 2 or features.shape[0] != 1:
        raise ValueError(f"Expected features [1, channels] for {description}")

    return normalize_prototype_vector(features[0].float(), description)


class CAREWSMFusionPrototypes:
    """Store full TRAIN prototypes and replacements for contributing participants."""

    def __init__(
        self,
        train_dataset: "CAREWSMFusionDataset",
        modalities: list[str],
        scope: str = "global",
        feature_keys: dict[str, dict[str, str]] | None = None,
        corpora: tuple[str, ...] = CORPORA,
    ) -> None:
        if scope not in ("global", "corpus"):
            raise ValueError("Prototype scope must be 'global' or 'corpus'")

        self.scope = scope
        self.modalities = tuple(modalities)
        if feature_keys is not None and not isinstance(feature_keys, dict):
            raise ValueError(
                "Prototype feature keys must map modalities to disease keys"
            )

        configured_keys = feature_keys if feature_keys is not None else {}
        unknown = set(configured_keys).difference(modalities)
        if unknown:
            raise ValueError(
                f"Feature keys configured for non-prototype modalities: {sorted(unknown)}"
            )

        self.feature_keys: dict[str, dict[str, str]] = {}
        for modality in modalities:
            keys = configured_keys.get(
                modality, dict.fromkeys(TARGETS, "shared_features")
            )
            if not isinstance(keys, dict) or keys.keys() != set(TARGETS):
                raise ValueError(f"Specify both disease feature keys for {modality}")

            for task, key in keys.items():
                if key not in ("shared_features", TASK_FEATURE_KEYS[task]):
                    raise ValueError(
                        f"Invalid prototype feature key for {modality} {task}: {key!r}"
                    )

            self.feature_keys[modality] = dict(keys)

        participant_records: dict[
            PrototypeGroup,
            dict[tuple[str, str], tuple[torch.Tensor, int]],
        ] = {}
        dimensions: dict[tuple[str, str], int] = {}
        for record in train_dataset.records:
            corpus = record["corpus"]
            participant = (corpus, record["participant_id"])
            for modality in modalities:
                path = record["artifact_paths"][modality]
                artifact, shared, _ = train_dataset.load_artifact(path)
                vectors = self.record_vectors(modality, artifact, shared, path)
                for task in TARGETS:
                    vector = vectors[task]
                    space = (modality, task)
                    if dimensions.setdefault(space, vector.numel()) != vector.numel():
                        raise ValueError(
                            f"Inconsistent TRAIN feature width for {modality} {task} in {path}"
                        )

                    label = record["targets"][task]
                    if label is None:
                        continue

                    group = self.group(modality, task, label, corpus)
                    records = participant_records.setdefault(group, {})
                    if participant in records:
                        record_sum, record_count = records[participant]
                        records[participant] = (record_sum + vector, record_count + 1)
                    else:
                        records[participant] = (vector, 1)

        self.full: dict[PrototypeGroup, torch.Tensor] = {}
        self.leave_one_out: dict[
            PrototypeGroup, dict[tuple[str, str], torch.Tensor]
        ] = {}
        groups: PrototypeGroups = {}
        for corpus, modality, task, label in product(
            corpora if scope == "corpus" else (None,), modalities, TARGETS, (0.0, 1.0)
        ):
            group = self.group(modality, task, label, corpus)
            description = f"{modality} {task} class {int(label)} TRAIN prototype"
            if corpus is not None:
                description = f"{corpus} {description}"

            records = participant_records.get(group, {})
            participant_count = len(records)
            if participant_count == 0:
                raise ValueError(
                    f"Cannot build {description}: no observed participants"
                )

            if participant_count == 1:
                participant = next(iter(records))
                raise ValueError(
                    f"Cannot build {description} without {participant[0]}/"
                    f"{participant[1]}: no remaining participants"
                )

            contributions = {}
            for participant, (record_sum, record_count) in records.items():
                mean = record_sum / record_count
                contributions[participant] = normalize_prototype_vector(
                    mean,
                    f"{description}, participant {participant[0]}/{participant[1]}",
                )

            groups[group] = contributions, description

        self.fit_groups(groups)

    def fit_groups(self, groups: PrototypeGroups) -> None:
        """Fit each class from the shared participant-vector pipeline."""
        for group, (contributions, description) in groups.items():
            self.fit_group(group, contributions, description)

    def fit_group(
        self,
        group: PrototypeGroup,
        contributions: dict[tuple[str, str], torch.Tensor],
        description: str,
    ) -> tuple[float, float]:
        """Fit one class prototype and its leave-one-participant-out replacements."""
        start = perf_counter()
        participant_count = len(contributions)
        participant_sum = torch.stack(list(contributions.values())).sum(dim=0)
        self.full[group] = normalize_prototype_vector(
            participant_sum / participant_count, description
        )

        full_seconds = perf_counter() - start
        start = perf_counter()
        replacements = {}
        for participant, contribution in contributions.items():
            mean = (participant_sum - contribution) / (participant_count - 1)
            replacements[participant] = normalize_prototype_vector(
                mean,
                f"{description} without {participant[0]}/{participant[1]}",
            )

        self.leave_one_out[group] = replacements
        return full_seconds, perf_counter() - start

    def similarity(
        self, vector: torch.Tensor, prototype: torch.Tensor, description: str
    ) -> torch.Tensor:
        """Compare a recording with a single prototype."""
        if vector.shape != prototype.shape:
            raise ValueError(
                f"Expected {prototype.numel()} feature channels for {description}"
            )

        return F.cosine_similarity(vector, prototype, dim=-1)

    def record_vectors(
        self, modality: str, artifact: dict[str, Any], shared: torch.Tensor, path: Path
    ) -> dict[str, torch.Tensor]:
        """Read and normalize the two configured spaces for a recording."""
        vectors_by_key: dict[str, torch.Tensor] = {}
        vectors_by_task: dict[str, torch.Tensor] = {}
        for task, key in self.feature_keys[modality].items():
            if key not in vectors_by_key:
                features = shared
                if key != "shared_features":
                    if key not in artifact:
                        raise ValueError(
                            f"Missing prototype feature {key} for {modality} {task} in {path}"
                        )

                    array = np.asarray(artifact[key])
                    if (
                        array.ndim != 2
                        or array.shape[0] != 1
                        or array.shape[1] == 0
                        or not np.issubdtype(array.dtype, np.floating)
                        or not np.isfinite(array).all()
                    ):
                        raise ValueError(
                            f"Expected finite floating {key} [1, channels] in {path}"
                        )

                    features = torch.from_numpy(array)

                vectors_by_key[key] = prototype_record_vector(
                    features, f"{key} in {path}"
                )

            vectors_by_task[task] = vectors_by_key[key]

        return vectors_by_task

    def group(
        self, modality: str, task: str, label: float, corpus: str | None
    ) -> PrototypeGroup:
        """Return the class key in the configured scope."""
        if self.scope == "corpus":
            if corpus not in CORPORA:
                raise ValueError(f"Unknown corpus for prototype lookup: {corpus!r}")

            return (corpus, modality, task, label)

        return (modality, task, label)
