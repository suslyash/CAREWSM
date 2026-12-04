"""Validation-only AV-016 permutation, suppression and Audio-error diagnostics."""

from __future__ import annotations

import copy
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
OUT = ROOT / "reports/av016"
TASKS = ("depression", "parkinson")
MODALITIES = ("audio", "video", "text")


def metrics(
    preds: np.ndarray, targets: np.ndarray, observed: np.ndarray
) -> dict[str, float]:
    values = []
    result = {}
    for task in range(2):
        mask = observed[:, task]
        y = targets[mask, task].astype(int)
        p = (preds[mask, task] >= 0).astype(int)
        recalls = [
            float((p[y == cls] == cls).mean()) for cls in (0, 1) if np.any(y == cls)
        ]
        result[TASKS[task]] = float(np.mean(recalls))
        values.append(result[TASKS[task]])
    result["overall_uar"] = float(np.mean(values))
    return result


def collect(
    loader: DataLoader, model: torch.nn.Module
) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray, np.ndarray]:
    inputs = {name: [] for name in ("audio", "video", "text", "audio_logits")}
    targets, observed, predictions = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            output = model(batch)
            for name in inputs:
                inputs[name].append(batch.inputs[name].float())
            targets.append(batch.targets)
            observed.append(batch.masks["observed_targets"])
            predictions.append(output.preds)
    return (
        {name: torch.cat(values) for name, values in inputs.items()},
        torch.cat(targets).numpy(),
        torch.cat(observed).numpy(),
        torch.cat(predictions).numpy(),
    )


def batch_from(
    inputs: dict[str, torch.Tensor], targets: np.ndarray, observed: np.ndarray
) -> Batch:
    return Batch(
        inputs={name: value for name, value in inputs.items()},
        targets=torch.from_numpy(targets).float(),
        masks={"observed_targets": torch.from_numpy(observed).bool()},
        meta={},
    )


def evaluate_inputs(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    targets: np.ndarray,
    observed: np.ndarray,
    mask: torch.Tensor | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    model.eval()
    model.set_fixed_mask(mask)
    with torch.no_grad():
        output = model(batch_from(inputs, targets, observed))
    preds = output.preds.numpy()
    model.set_fixed_mask(None)
    return preds, metrics(preds, targets, observed)


def main() -> None:
    chimera_plugin.register()
    winners = json.loads((OUT / "selected_winners.json").read_text())
    contribution, suppression, errors = [], [], []
    for winner in winners:
        config_path = ROOT / winner["config"]
        config = ExperimentConfig.from_yaml(str(config_path))
        data = build_datamodule(
            config.section("data"), context=BuildContext(config=config, stage="eval")
        )
        model = build_model(
            config.section("model"), context=BuildContext(config=config, stage="eval")
        )
        state = torch.load(
            ROOT / winner["selected_checkpoint"], map_location="cpu", weights_only=True
        )
        model.load_state_dict(state["model_state_dict"])
        fold_metrics = {
            "configuration": winner["configuration"],
            "fold": winner["fold"],
        }
        for view_name in ("val_care", "val_wsm"):
            loader = DataLoader(
                data.val_dataset[view_name],
                batch_size=256,
                shuffle=False,
                collate_fn=trimodal_collate,
            )
            inputs, targets, observed, base_preds = collect(loader, model)
            base = inputs["audio_logits"][:, 0].numpy()
            normal_preds, normal = evaluate_inputs(model, inputs, targets, observed)
            fold_metrics[view_name] = normal
            for modality_index, modality in enumerate(MODALITIES):
                for seed in range(100, 110):
                    generator = np.random.default_rng(seed)
                    order = generator.permutation(len(targets))
                    changed = {name: value.clone() for name, value in inputs.items()}
                    changed[modality] = inputs[modality][order]
                    perm_preds, perm = evaluate_inputs(
                        model, changed, targets, observed
                    )
                    changed_mask = observed & ((perm_preds >= 0) != (normal_preds >= 0))
                    contribution.append(
                        {
                            "configuration": winner["configuration"],
                            "fold": winner["fold"],
                            "corpus": view_name,
                            "modality": modality,
                            "seed": seed,
                            "normal": normal,
                            "permuted": perm,
                            "overall_uar_change": perm["overall_uar"]
                            - normal["overall_uar"],
                            "mean_abs_final_logit_difference": float(
                                np.abs(perm_preds - normal_preds).mean()
                            ),
                            "changed_binary_fraction": float(
                                changed_mask.sum() / max(observed.sum(), 1)
                            ),
                        }
                    )
            for name, mask in {
                "all_active": torch.zeros((len(targets), 3), dtype=torch.bool),
                "video_suppressed": torch.tensor([False, True, False]).repeat(
                    len(targets), 1
                ),
                "text_suppressed": torch.tensor([False, False, True]).repeat(
                    len(targets), 1
                ),
                "audio_feature_suppressed": torch.tensor([True, False, False]).repeat(
                    len(targets), 1
                ),
                "audio_video_suppressed": torch.tensor([True, True, False]).repeat(
                    len(targets), 1
                ),
            }.items():
                sup_preds, sup = evaluate_inputs(model, inputs, targets, observed, mask)
                changed_mask = observed & ((sup_preds >= 0) != (normal_preds >= 0))
                suppression.append(
                    {
                        "configuration": winner["configuration"],
                        "fold": winner["fold"],
                        "corpus": view_name,
                        "condition": name,
                        "metrics": sup,
                        "overall_uar_change": sup["overall_uar"]
                        - normal["overall_uar"],
                        "mean_abs_final_logit_difference": float(
                            np.abs(sup_preds - normal_preds).mean()
                        ),
                        "changed_binary_fraction": float(
                            changed_mask.sum() / max(observed.sum(), 1)
                        ),
                    }
                )
            audio_correct = (base >= 0) == (targets == 1)
            fusion_correct = (normal_preds >= 0) == (targets == 1)
            observed_mask = observed.astype(bool)
            corrected = observed_mask & ~audio_correct & fusion_correct
            damaged = observed_mask & audio_correct & ~fusion_correct
            bins = [0, 0.5, 1, 2, 3, 4, np.inf]
            interval_rows = []
            for left, right in zip(bins[:-1], bins[1:]):
                in_bin = (np.abs(base) >= left) & (np.abs(base) < right) & observed_mask
                interval_rows.append(
                    {
                        "interval": f"[{left}, {right})",
                        "observed": int(in_bin.sum()),
                        "corrected": int((corrected & in_bin).sum()),
                        "damaged": int((damaged & in_bin).sum()),
                    }
                )
            errors.append(
                {
                    "configuration": winner["configuration"],
                    "fold": winner["fold"],
                    "corpus": view_name,
                    "audio_baseline": metrics(base, targets, observed),
                    "fusion": normal,
                    "corrected": int(corrected.sum()),
                    "damaged": int(damaged.sum()),
                    "changed": int(
                        (observed_mask & ((base >= 0) != (normal_preds >= 0))).sum()
                    ),
                    "intervals": interval_rows,
                }
            )
    (OUT / "modality_contribution.json").write_text(
        json.dumps(contribution, indent=2) + "\n"
    )
    (OUT / "audio_error_analysis.json").write_text(json.dumps(errors, indent=2) + "\n")
    (OUT / "suppression_diagnostics.json").write_text(
        json.dumps(suppression, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
