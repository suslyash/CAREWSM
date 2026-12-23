"""Fit participant-balanced disease prototypes on eligible TRAIN recordings."""

from typing import TYPE_CHECKING

import torch

from common.carewsm_split_metadata import TARGETS

if TYPE_CHECKING:
    from fusion.data.carewsm_fusion_dataset import CAREWSMFusionDataset


def normalize_prototype_vector(vector: torch.Tensor, description: str) -> torch.Tensor:
    """Normalize a vector and reject undefined cosine directions."""
    norm = torch.linalg.vector_norm(vector)
    if not torch.isfinite(norm) or norm == 0:
        raise ValueError(f"Expected a finite nonzero vector for {description}")

    return vector / norm


def prototype_record_vector(features: torch.Tensor, description: str) -> torch.Tensor:
    """Read the single saved embedding for a recording as a float32 unit vector."""
    if features.ndim != 2 or features.shape[0] != 1:
        raise ValueError(f"Expected shared features [1, channels] for {description}")

    return normalize_prototype_vector(features[0].float(), description)


class CAREWSMFusionPrototypes:
    """Store full TRAIN prototypes and replacements for contributing participants."""

    def __init__(
        self, train_dataset: "CAREWSMFusionDataset", modalities: list[str]
    ) -> None:
        participant_records: dict[
            tuple[str, str, float],
            dict[tuple[str, str], tuple[torch.Tensor, int]],
        ] = {}
        dimensions: dict[str, int] = {}
        for index, record in enumerate(train_dataset.records):
            participant = (record["corpus"], record["participant_id"])
            inputs = train_dataset[index]["inputs"]
            for modality in modalities:
                description = f"{modality} {record['corpus']}/{record['sample_id']}"
                vector = prototype_record_vector(
                    inputs[f"{modality}_features"], description
                )
                if dimensions.setdefault(modality, vector.numel()) != vector.numel():
                    raise ValueError(
                        f"Inconsistent TRAIN feature width for {description}"
                    )

                for task in TARGETS:
                    label = record["targets"][task]
                    if label is None:
                        continue

                    group = (modality, task, label)
                    records = participant_records.setdefault(group, {})
                    if participant in records:
                        record_sum, record_count = records[participant]
                        records[participant] = (record_sum + vector, record_count + 1)
                    else:
                        records[participant] = (vector, 1)

        self.full: dict[tuple[str, str, float], torch.Tensor] = {}
        self.leave_one_out: dict[
            tuple[str, str, float], dict[tuple[str, str], torch.Tensor]
        ] = {}
        for modality in modalities:
            for task in TARGETS:
                for label in (0.0, 1.0):
                    group = (modality, task, label)
                    description = (
                        f"{modality} {task} class {int(label)} TRAIN prototype"
                    )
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

                    participant_sum = torch.stack(list(contributions.values())).sum(
                        dim=0
                    )
                    self.full[group] = normalize_prototype_vector(
                        participant_sum / participant_count, description
                    )

                    replacements = {}
                    for participant, contribution in contributions.items():
                        mean = (participant_sum - contribution) / (
                            participant_count - 1
                        )
                        replacements[participant] = normalize_prototype_vector(
                            mean,
                            f"{description} without {participant[0]}/{participant[1]}",
                        )

                    self.leave_one_out[group] = replacements
