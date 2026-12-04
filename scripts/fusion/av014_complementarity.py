"""Measure stored Audio, Video and Text logit complementarity on validation only."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import yaml
from fusion.data.carewsm_trimodal_datamodule import CAREWSMTrimodalDataModule

ROOT = Path(__file__).resolve().parents[2]


def uar(pred, target):
    return float(
        np.mean(
            [
                (pred[target == label] == label).mean()
                for label in (0, 1)
                if np.any(target == label)
            ]
        )
    )


def collect(source, fold):
    config = yaml.safe_load(
        (ROOT / "configs/fusion/av014" / f"f5__fold{fold}.yaml").read_text()
    )
    data = CAREWSMTrimodalDataModule(
        **(config["data"]["params"] | {"text_source": source, "num_workers": 0})
    )
    out = {}
    for view in ("val_care", "val_wsm"):
        ds = data.val_dataset[view]
        rows = data.views[view]
        arrays = {
            k: np.stack(
                [ds[i]["inputs"][f"{k}_logits"][0].numpy() for i in range(len(ds))]
            )
            for k in ("audio", "video", "text")
        }
        targets = np.array(
            [[r["targets"]["depression"], r["targets"]["parkinson"]] for r in rows],
            float,
        )
        out[view] = {**arrays, "targets": targets}
    return out


def main():
    results = {}
    for source in ("text_id9", "text_id10"):
        for fold in range(5):
            for view, v in collect(source, fold).items():
                for i, task in enumerate(("depression", "parkinson")):
                    m = np.isfinite(v["targets"][:, i])
                    y = v["targets"][m, i].astype(int)
                    pred = {k: v[k][m, i] >= 0 for k in ("audio", "video", "text")}

                    def complement(names):
                        correct = np.column_stack([pred[n] == y for n in names])
                        oracle = np.where(correct.any(1), y, pred[names[0]])
                        return {
                            "oracle_uar": uar(oracle, y),
                            "errors_corrected_by_oracle": int(
                                ((pred[names[0]] != y) & correct.any(1)).sum()
                            ),
                            "shared_errors": int((~correct.any(1)).sum()),
                        }

                    key = f"{source}/{view}/{task}/fold{fold}"
                    results[key] = {
                        "audio_uar": uar(pred["audio"], y),
                        "video_uar": uar(pred["video"], y),
                        "text_uar": uar(pred["text"], y),
                        "audio_video": complement(("audio", "video")),
                        "audio_text": complement(("audio", "text")),
                        "audio_video_text": complement(("audio", "video", "text")),
                        "audio_errors_corrected_by_video": int(
                            ((pred["audio"] != y) & (pred["video"] == y)).sum()
                        ),
                        "audio_errors_corrected_by_text": int(
                            ((pred["audio"] != y) & (pred["text"] == y)).sum()
                        ),
                        "video_errors_corrected_by_audio": int(
                            ((pred["video"] != y) & (pred["audio"] == y)).sum()
                        ),
                        "text_errors_corrected_by_audio": int(
                            ((pred["text"] != y) & (pred["audio"] == y)).sum()
                        ),
                    }
    (ROOT / "reports/av014/unimodal_complementarity.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
