"""Measure stored-logit complementarity on validation only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from fusion.data.carewsm_trimodal_datamodule import CAREWSMTrimodalDataModule

ROOT = Path(__file__).resolve().parents[2]


def uar(prediction: np.ndarray, target: np.ndarray) -> float:
    recalls = []
    for label in (0, 1):
        mask = target == label
        recalls.append(
            float((prediction[mask] == label).mean()) if mask.any() else float("nan")
        )
    return float(np.nanmean(recalls))


def collect(source: str, fold: int) -> dict[str, dict[str, np.ndarray]]:
    config = yaml.safe_load(
        (ROOT / "configs/fusion/av014" / f"f5__fold{fold}.yaml").read_text()
    )
    params = config["data"]["params"] | {"text_source": source, "num_workers": 0}
    data = CAREWSMTrimodalDataModule(**params)
    output = {}
    for view_name in ("val_care", "val_wsm"):
        rows = data.views[view_name]
        dataset = data.val_dataset[view_name]
        logits = np.stack(
            [
                dataset[index]["inputs"]["audio_logits"][0].numpy()
                for index in range(len(dataset))
            ]
        )
        text_logits = np.stack(
            [
                dataset[index]["inputs"]["text_logits"][0].numpy()
                for index in range(len(dataset))
            ]
        )
        targets = np.array(
            [
                [row["targets"]["depression"], row["targets"]["parkinson"]]
                for row in rows
            ],
            dtype=float,
        )
        output[view_name] = {"audio": logits, "text": text_logits, "targets": targets}
    return output


def main() -> None:
    results = {}
    for text_source in ("text_id9", "text_id10"):
        for fold in range(5):
            for view, values in collect(text_source, fold).items():
                for task_index, task in enumerate(("depression", "parkinson")):
                    observed = np.isfinite(values["targets"][:, task_index])
                    target = values["targets"][observed, task_index].astype(int)
                    audio = values["audio"][observed, task_index] >= 0
                    text = values["text"][observed, task_index] >= 0
                    key = f"{text_source}/{view}/{task}/fold{fold}"
                    results[key] = {
                        "audio_uar": uar(audio, target),
                        "text_uar": uar(text, target),
                        "audio_errors_corrected_by_text": int(
                            ((audio != target) & (text == target)).sum()
                        ),
                        "text_errors_corrected_by_audio": int(
                            ((text != target) & (audio == target)).sum()
                        ),
                        "shared_errors": int(
                            ((audio != target) & (text != target)).sum()
                        ),
                        "oracle_uar": uar(
                            np.where(
                                audio == target,
                                target,
                                np.where(text == target, target, audio),
                            ),
                            target,
                        ),
                    }
    (ROOT / "reports/av014/unimodal_complementarity.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
