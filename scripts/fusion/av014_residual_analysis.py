"""Validation-only residual and modality diagnostics for completed AV-014."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from chimera_ml.core.config import ExperimentConfig
from chimera_ml.training.builders import BuildContext, build_datamodule, build_model
from torch.utils.data import DataLoader

import chimera_plugin
from fusion.data.carewsm_trimodal_dataset import trimodal_collate

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/av014"
TARGETS = ("depression", "parkinson")
VIEWS = ("val_care", "val_wsm")
CONFIGURATIONS = ("F1", "F3", "F5", "F7")


def percentile(values: np.ndarray) -> dict[str, float]:
    return {str(q): float(np.percentile(values, q)) for q in (50, 90, 95, 99)}


def recall_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    healthy = target == 0
    patient = target == 1
    healthy_recall = float((prediction[healthy] == 0).mean())
    patient_recall = float((prediction[patient] == 1).mean())
    return {
        "uar": (healthy_recall + patient_recall) / 2,
        "patient_recall": patient_recall,
        "healthy_recall": healthy_recall,
    }


def evaluate_checkpoint(config_path: Path, checkpoint_path: Path) -> dict[str, Any]:
    config = ExperimentConfig.from_yaml(str(config_path))
    context = BuildContext(config=config, stage="eval")
    config.section("data").get("params")["num_workers"] = 0
    data = build_datamodule(config.section("data"), context=context)
    model = build_model(config.section("model"), context=context)
    initial_model = build_model(config.section("model"), context=context)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    initial_model.eval()
    result: dict[str, Any] = {}
    for view in VIEWS:
        loader = DataLoader(
            data.val_dataset[view],
            batch_size=32,
            shuffle=False,
            num_workers=0,
            collate_fn=trimodal_collate,
        )
        collected = {
            key: [] for key in ("base", "pred", "delta", "gate", "target", "observed")
        }
        init_errors = []
        for batch in loader:
            with torch.no_grad():
                output = model(batch)
                initial = initial_model(batch)
            collected["base"].append(output.aux["base_logits"].numpy())
            collected["pred"].append(output.preds.numpy())
            collected["delta"].append(output.aux["effective_delta"].numpy())
            collected["gate"].append(output.aux["gate"].numpy())
            collected["target"].append(batch.targets.numpy())
            collected["observed"].append(batch.masks["observed_targets"].numpy())
            init_errors.append(
                float((initial.preds - batch.inputs["audio_logits"][:, 0]).abs().max())
            )
        arrays = {key: np.concatenate(value) for key, value in collected.items()}
        view_result: dict[str, Any] = {
            "initialization_max_abs_error": max(init_errors),
            "tasks": {},
        }
        for task_index, task in enumerate(TARGETS):
            observed = arrays["observed"][:, task_index].astype(bool)
            target = arrays["target"][observed, task_index].astype(int)
            base_logits = arrays["base"][observed, task_index]
            predictions = arrays["pred"][observed, task_index]
            base_prediction = base_logits >= 0
            prediction = predictions >= 0
            residual = arrays["delta"][observed, task_index]
            gates = arrays["gate"][observed, task_index]
            ratio = np.abs(residual) / np.maximum(np.abs(base_logits), 1e-8)
            base_errors = base_prediction != target
            corrected = base_errors & (prediction == target)
            damaged = (~base_errors) & (prediction != target)
            view_result["tasks"][task] = {
                "sample_count": int(target.size),
                "audio_baseline": recall_metrics(base_prediction, target),
                "corrected_model": recall_metrics(prediction, target),
                "audio_errors_corrected": int(corrected.sum()),
                "correct_audio_damaged": int(damaged.sum()),
                "changed_prediction_fraction": float(
                    (base_prediction != prediction).mean()
                ),
                "audio_logit_mean": float(base_logits.mean()),
                "audio_logit_sd": float(base_logits.std()),
                "audio_logit_abs_percentiles": percentile(np.abs(base_logits)),
                "effective_residual_abs_percentiles": percentile(np.abs(residual)),
                "residual_to_audio_abs_percentiles": percentile(ratio),
                "gate_mean": float(gates.mean()),
                "gate_sd": float(gates.std()),
            }
        result[view] = view_result
    return result


def main() -> None:
    chimera_plugin.register()
    selected = json.loads((REPORT / "validation_results.json").read_text())
    diagnostics = {}
    for configuration in CONFIGURATIONS:
        diagnostics[configuration] = {}
        for row in selected:
            if row["configuration"] != configuration:
                continue
            print(configuration, row["fold"], flush=True)
            diagnostics[configuration][row["fold"]] = evaluate_checkpoint(
                ROOT / row["config"], Path(row["checkpoint"])
            )
    (REPORT / "residual_analysis.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
