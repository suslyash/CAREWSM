"""Dataset for saved CAREWSM modality features and logits."""

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from common.carewsm_split_metadata import CORPORA, TARGETS
from fusion.data.carewsm_fusion_prototypes import CAREWSMFusionPrototypes


class CAREWSMFusionDataset(Dataset[dict[str, Any]]):
    """Load saved modality tensors and optional prototype scores and loss weights."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        prototypes: CAREWSMFusionPrototypes | None = None,
        leave_one_participant_out: bool = False,
        participant_weights: torch.Tensor | None = None,
        source_corpus: str | None = None,
        all_corpus_prototypes: bool = False,
    ) -> None:
        self.records = records
        self.prototypes = prototypes
        self.leave_one_participant_out = leave_one_participant_out
        self.participant_weights = participant_weights
        self.source_corpus = source_corpus
        self.all_corpus_prototypes = all_corpus_prototypes

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def load_artifact(path: Path) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
        """Read an artifact once and validate its shared embedding and logits."""
        with path.open("rb") as handle:
            artifact = pickle.load(handle)

        for key in ("shared_features", "logits"):
            if key not in artifact:
                raise ValueError(f"Missing required artifact field {key} in {path}")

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

        return artifact, torch.from_numpy(features), torch.from_numpy(logits)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        corpus = record["corpus"]
        # Select the trained residual branch while retaining the recording identity.
        reference_corpus = self.source_corpus or corpus
        inputs = {
            "corpus_id": torch.tensor(CORPORA.index(reference_corpus), dtype=torch.long)
        }
        if self.participant_weights is not None:
            inputs["participant_weights"] = self.participant_weights[index]

        participant = None
        if self.leave_one_participant_out and self.prototypes is not None:
            participant = (corpus, record["participant_id"])

        prototype_corpora = (
            CORPORA if self.all_corpus_prototypes else (reference_corpus,)
        )
        for modality, path in record["artifact_paths"].items():
            artifact, shared, logits = self.load_artifact(path)
            inputs[f"{modality}_features"] = shared
            inputs[f"{modality}_logits"] = logits

            if self.prototypes is not None and modality in self.prototypes.modalities:
                vectors = self.prototypes.record_vectors(
                    modality, artifact, shared, path
                )
                for prototype_corpus in prototype_corpora:
                    scores = []
                    for task in TARGETS:
                        vector = vectors[task]
                        similarities = []
                        for label in (1.0, 0.0):
                            group = self.prototypes.group(
                                modality, task, label, prototype_corpus
                            )
                            prototype = self.prototypes.full[group]
                            if participant is not None:
                                prototype = self.prototypes.leave_one_out[group].get(
                                    participant, prototype
                                )

                            similarities.append(
                                self.prototypes.similarity(
                                    vector, prototype, f"{modality} {task} in {path}"
                                )
                            )

                        scores.append(similarities[0] - similarities[1])

                    key = f"{modality}_prototype_scores"
                    if self.all_corpus_prototypes:
                        key = f"{key}_{prototype_corpus.lower()}"

                    inputs[key] = torch.stack(scores)

        labels = [record["targets"][task] for task in TARGETS]
        observed = torch.tensor(
            [label is not None for label in labels], dtype=torch.bool
        )
        targets = torch.tensor(
            [float("nan") if label is None else label for label in labels],
            dtype=torch.float32,
        )

        meta: dict[str, Any] = {"observed_targets": observed}
        if self.source_corpus is not None or self.all_corpus_prototypes:
            meta.update(
                corpus=corpus,
                corpus_id=CORPORA.index(corpus),
                participant_id=record["participant_id"],
                sample_id=record["sample_id"],
            )

        return {
            "inputs": inputs,
            "targets": targets,
            "meta": meta,
        }
