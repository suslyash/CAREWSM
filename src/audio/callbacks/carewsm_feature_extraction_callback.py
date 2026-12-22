"""Persist fold-specific recording representations from cached evaluation outputs."""

from __future__ import annotations

import json
import hashlib
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from chimera_ml.callbacks.base import BaseCallback
from chimera_ml.core.registry import CALLBACKS


class CAREWSMFeatureExtractionCallback(BaseCallback):
    """Write new recording pickles without replacing existing extraction results."""

    def __init__(
        self,
        source: str,
        fold: int,
        care_root: str,
        wsm_root: str,
        report_path: str,
    ) -> None:
        self.source = source
        self.fold = fold
        self.artifact_id = f"{source}_fold{fold}"
        self.roots = {"CARE": Path(care_root), "WSM": Path(wsm_root)}
        self.report_path = Path(report_path)

    def on_epoch_end(self, trainer: Any, epoch: int, logs: dict[str, float]) -> None:
        del epoch, logs
        digest = hashlib.sha256()
        for name, value in sorted(trainer.model.state_dict().items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        checkpoint_id = digest.hexdigest()[:16]
        artifact_id = f"{self.artifact_id}-{checkpoint_id}"
        report: dict[str, Any] = {
            "source": self.source,
            "fold": self.fold,
            "artifact_id": artifact_id,
            "created": 0,
            "existing": 0,
            "failed": [],
            "loaders": {},
        }
        for split, cached in trainer.cached_outputs.items():
            counts = {"created": 0, "existing": 0, "failed": 0}
            report["loaders"][split] = counts
            if cached.features is None or cached.sample_meta is None:
                raise ValueError(f"Missing extraction cache for {split}")

            features = cached.features.detach().cpu().numpy()
            logits = cached.preds.detach().cpu().numpy()
            if features.ndim != 2 or features.shape[1] == 0 or features.shape[1] % 3:
                raise ValueError("expected packed [batch, 3 * embedding_dim] features")

            embedding_dim = features.shape[1] // 3

            for values, prediction, meta in zip(
                features, logits, cached.sample_meta, strict=True
            ):
                prediction = prediction.astype(np.float32)
                profile = str(meta["profile_id"]).removeprefix("PROFILE_")
                video = str(meta["video_id"]).removeprefix("VIDEO_")
                path = (
                    self.roots[meta["corpus"]]
                    / "extracted_unimodal"
                    / meta["label_id"]
                    / meta["subgroup"]
                    / f"PROFILE_{profile}"
                    / f"VIDEO_{video}"
                    / f"{self.source}_fold{self.fold}.pickle"
                )
                if path.exists():
                    with path.open("rb") as handle:
                        existing = pickle.load(handle)
                    if existing.get("artifact_id") != artifact_id:
                        raise ValueError(
                            f"Artifact identity mismatch for existing file: {path}"
                        )
                    counts["existing"] += 1
                    report["existing"] += 1
                    continue

                payload = {
                    "shared_features": values[None, :embedding_dim].astype(np.float32),
                    "depression_features": values[
                        None, embedding_dim : 2 * embedding_dim
                    ].astype(np.float32),
                    "pd_features": values[None, 2 * embedding_dim :].astype(np.float32),
                    "logits": prediction,
                    "probs": (1.0 / (1.0 + np.exp(-prediction))).astype(np.float32),
                    "artifact_id": artifact_id,
                }
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as handle:
                        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
                except FileExistsError:
                    counts["existing"] += 1
                    report["existing"] += 1
                except (OSError, pickle.PickleError) as exc:
                    counts["failed"] += 1
                    report["failed"].append({"path": str(path), "error": str(exc)})
                else:
                    counts["created"] += 1
                    report["created"] += 1

        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        with self.report_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)

        if report["failed"]:
            raise RuntimeError(f"Some audio exports failed. See {self.report_path}")


@CALLBACKS.register("carewsm_feature_extraction_callback")
def carewsm_feature_extraction_callback(
    context: Any | None = None, **params: Any
) -> CAREWSMFeatureExtractionCallback:
    return CAREWSMFeatureExtractionCallback(**params)
