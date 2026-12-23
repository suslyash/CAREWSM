"""Dataset for saved CAREWSM modality features and logits."""

import pickle
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from common.carewsm_split_metadata import CORPORA, TARGETS
from fusion.data.carewsm_fusion_prototypes import (
    CAREWSMFusionPrototypes,
    prototype_record_vector,
)


class CAREWSMFusionDataset(Dataset[dict[str, Any]]):
    """Load saved modality tensors and optional disease prototype scores."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        prototypes: CAREWSMFusionPrototypes | None = None,
        leave_one_participant_out: bool = False,
    ) -> None:
        self.records = records
        self.prototypes = prototypes
        self.leave_one_participant_out = leave_one_participant_out

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        corpus = record["corpus"]
        inputs = {"corpus_id": torch.tensor(CORPORA.index(corpus), dtype=torch.long)}
        participant = None
        if self.leave_one_participant_out and self.prototypes is not None:
            participant = (corpus, record["participant_id"])

        for modality, path in record["artifact_paths"].items():
            with path.open("rb") as handle:
                artifact = pickle.load(handle)

            features = np.asarray(artifact["shared_features"])
            logits = np.asarray(artifact["logits"], dtype=np.float32)
            if (
                features.ndim != 2
                or features.shape[0] == 0
                or features.shape[1] == 0
                or not np.issubdtype(features.dtype, np.floating)
                or not np.isfinite(features).all()
            ):
                raise ValueError(f"Expected finite shared features [T, D] in {path}")

            if logits.shape != (2,) or not np.isfinite(logits).all():
                raise ValueError(
                    f"Expected finite Depression/Parkinson logits [2] in {path}"
                )

            feature_tensor = torch.from_numpy(features)
            inputs[f"{modality}_features"] = feature_tensor
            inputs[f"{modality}_logits"] = torch.from_numpy(logits)

            if self.prototypes is not None and modality in self.prototypes.modalities:
                vector = prototype_record_vector(feature_tensor, str(path))
                scores = []
                for task in TARGETS:
                    similarities = []
                    for label in (1.0, 0.0):
                        group = self.prototypes.group(modality, task, label, corpus)
                        prototype = self.prototypes.full[group]
                        if participant is not None:
                            prototype = self.prototypes.leave_one_out[group].get(
                                participant, prototype
                            )

                        if vector.shape != prototype.shape:
                            raise ValueError(
                                f"Expected {prototype.numel()} shared feature channels "
                                f"in {path}"
                            )

                        similarities.append(
                            F.cosine_similarity(vector, prototype, dim=-1)
                        )

                    scores.append(similarities[0] - similarities[1])

                inputs[f"{modality}_prototype_scores"] = torch.stack(scores)

        labels = [record["targets"][task] for task in TARGETS]
        observed = torch.tensor(
            [label is not None for label in labels], dtype=torch.bool
        )
        targets = torch.tensor(
            [float("nan") if label is None else label for label in labels],
            dtype=torch.float32,
        )

        return {
            "inputs": inputs,
            "targets": targets,
            "meta": {
                "observed_targets": observed,
            },
        }
