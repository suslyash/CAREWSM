"""Validation-only F7 modality permutation diagnostics."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.config import ExperimentConfig
from chimera_ml.training.builders import BuildContext, build_datamodule, build_model
from torch.utils.data import DataLoader
import chimera_plugin
from fusion.data.carewsm_trimodal_dataset import trimodal_collate

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/av014"


def metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    healthy = target == 0
    patient = target == 1
    h = float((prediction[healthy] == 0).mean())
    p = float((prediction[patient] == 1).mean())
    return {"uar": (h + p) / 2, "patient_recall": p, "healthy_recall": h}


def collect_fold(fold: int):
    rows = json.loads((REPORT / "validation_results.json").read_text())
    row = next(r for r in rows if r["configuration"] == "F7" and r["fold"] == str(fold))
    config = ExperimentConfig.from_yaml(str(ROOT / row["config"]))
    config.section("data").get("params")["num_workers"] = 0
    context = BuildContext(config=config, stage="eval")
    data = build_datamodule(config.section("data"), context=context)
    model = build_model(config.section("model"), context=context)
    model.load_state_dict(
        torch.load(row["checkpoint"], map_location="cpu", weights_only=True)[
            "model_state_dict"
        ]
    )
    model.eval()
    output = {}
    for view in ("val_care", "val_wsm"):
        loader = DataLoader(
            data.val_dataset[view],
            batch_size=32,
            shuffle=False,
            num_workers=0,
            collate_fn=trimodal_collate,
        )
        inputs_parts, targets, observed, intact = [], [], [], []
        for batch in loader:
            with torch.no_grad():
                result = model(batch)
            inputs_parts.append({k: v.clone() for k, v in batch.inputs.items()})
            targets.append(batch.targets.numpy())
            observed.append(batch.masks["observed_targets"].numpy())
            intact.append(result.preds.numpy())
        inputs = {
            k: torch.cat([part[k] for part in inputs_parts]) for k in inputs_parts[0]
        }
        output[view] = {
            "inputs": inputs,
            "target": np.concatenate(targets),
            "mask": np.concatenate(observed).astype(bool),
            "intact": np.concatenate(intact),
        }
    return model, output


def permuted_metrics(model, values, modality: str, seed: int):
    result = {}
    for view, payload in values.items():
        inputs = {k: v.clone() for k, v in payload["inputs"].items()}
        permutation = torch.from_numpy(
            np.random.default_rng(seed).permutation(len(payload["target"]))
        ).long()
        for key in inputs:
            if key.startswith(modality):
                inputs[key] = inputs[key][permutation]
        pred = []
        target = payload["target"]
        mask = payload["mask"]
        intact = payload["intact"]
        for start in range(0, len(target), 32):
            end = min(start + 32, len(target))
            batch = Batch(
                inputs={k: v[start:end] for k, v in inputs.items()},
                targets=torch.from_numpy(target[start:end]).float(),
                masks={"observed_targets": torch.from_numpy(mask[start:end])},
                meta={},
            )
            with torch.no_grad():
                pred.append(model(batch).preds.numpy())
        pred = np.concatenate(pred)
        tasks = {}
        for i, task in enumerate(("depression", "parkinson")):
            valid = mask[:, i]
            labels = target[valid, i].astype(int)
            a = intact[valid, i] >= 0
            b = pred[valid, i] >= 0
            tasks[task] = {
                "intact": metrics(a, labels),
                "permuted": metrics(b, labels),
                "uar_change": metrics(b, labels)["uar"] - metrics(a, labels)["uar"],
                "mean_absolute_final_logit_difference": float(
                    np.abs(pred[valid, i] - intact[valid, i]).mean()
                ),
                "changed_binary_prediction_fraction": float((a != b).mean()),
            }
        result[view] = tasks
    return result


def main():
    chimera_plugin.register()
    output = {}
    for modality in ("video", "text"):
        output[modality] = {}
        for fold in range(5):
            model, values = collect_fold(fold)
            for seed in range(100, 110):
                output[modality].setdefault(str(seed), {})[str(fold)] = (
                    permuted_metrics(model, values, modality, seed)
                )
    (REPORT / "modality_contribution.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
