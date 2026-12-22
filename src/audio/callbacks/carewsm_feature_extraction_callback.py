"""Save recording-level audio embeddings and predictions."""

import pickle
from pathlib import Path
from typing import Any

import torch
from chimera_ml.callbacks.base import BaseCallback
from chimera_ml.core.registry import CALLBACKS
from chimera_ml.training.builders import BuildContext

from audio.data.carewsm_audio_datamodule import CAREWSMAudioDataModule


class CAREWSMFeatureExtractionCallback(BaseCallback):
    """Export cached audio embeddings for each recording."""

    def __init__(
        self,
        name: str,
        fold: int,
        care_root: Path,
        wsm_root: Path,
    ) -> None:
        self.name = name
        self.fold = fold
        self.roots = {
            "CARE": care_root,
            "WSM": wsm_root,
        }

    def on_epoch_end(
        self,
        trainer: Any,
        epoch: int,
        logs: dict[str, float],
    ) -> None:
        for split, cached in trainer.cached_outputs.items():
            if not isinstance(cached.features, torch.Tensor):
                raise ValueError(f"Missing feature tensor for {split}")

            if not isinstance(cached.preds, torch.Tensor):
                raise ValueError(f"Missing prediction tensor for {split}")

            if cached.sample_meta is None:
                raise ValueError(f"Missing sample metadata for {split}")

            features = cached.features.float()
            logits = cached.preds.float()

            if (
                features.ndim != 2
                or features.shape[1] == 0
                or features.shape[1] % 3 != 0
            ):
                raise ValueError("Expected features [N, 3 * D]")

            if logits.shape != (features.shape[0], 2):
                raise ValueError("Expected logits [N, 2]")

            if len(cached.sample_meta) != features.shape[0]:
                raise ValueError("Features and metadata counts do not match")

            shared, depression, parkinson = features.chunk(3, dim=-1)
            probs = (1.0 / (1.0 + torch.exp(-logits.half()))).float()

            for index, meta in enumerate(cached.sample_meta):
                profile = str(meta["profile_id"]).removeprefix("PROFILE_")
                video = str(meta["video_id"]).removeprefix("VIDEO_")

                path = (
                    self.roots[meta["corpus"]]
                    / "extracted_unimodal"
                    / meta["label_id"]
                    / meta["subgroup"]
                    / f"PROFILE_{profile}"
                    / f"VIDEO_{video}"
                    / f"{self.name}_fold{self.fold}.pickle"
                )

                payload = {
                    "shared_features": shared[index:index + 1].numpy(),
                    "depression_features": depression[index:index + 1].numpy(),
                    "pd_features": parkinson[index:index + 1].numpy(),
                    "logits": logits[index].numpy(),
                    "probs": probs[index].numpy(),
                }

                path.parent.mkdir(parents=True, exist_ok=True)

                with path.open("wb") as handle:
                    pickle.dump(
                        payload,
                        handle,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )

            self._info(
                trainer,
                f"Extracted {len(cached.sample_meta)} recordings from {split}",
            )


@CALLBACKS.register("carewsm_feature_extraction_callback")
def carewsm_feature_extraction_callback(
    name: str,
    context: BuildContext,
) -> CAREWSMFeatureExtractionCallback:
    """Build the audio feature extraction callback."""
    datamodule = context.get("data.module")

    if not isinstance(datamodule, CAREWSMAudioDataModule):
        raise ValueError("CAREWSMAudioDataModule is required")

    return CAREWSMFeatureExtractionCallback(
        name=name,
        fold=datamodule.fold,
        care_root=datamodule.care_root,
        wsm_root=datamodule.wsm_root,
    )