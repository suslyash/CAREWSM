"""Audit real TRAIN/VAL inputs and original-cohort equivalence before training."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from chimera_ml.core.config import ExperimentConfig
from chimera_ml.training.builders import (
    BuildContext,
    build_callbacks,
    build_datamodule,
    build_loss,
    build_metrics,
    build_model,
    build_optimizer,
)
from chimera_ml.utils.seed import define_seed

import chimera_plugin
from collect_results import atomic_write, sha256
from generate_feature_anchor import CONFIGS, ROOT
from fusion.data.carewsm_trimodal_dataset import load_pickle_logits, trimodal_collate


def cohort_fingerprint(records: list[dict]) -> str:
    identity = [
        {
            key: record[key]
            for key in (
                "corpus",
                "sample_id",
                "profile_id",
                "video_id",
                "targets",
                "artifact_paths",
            )
        }
        for record in records
    ]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def verify() -> None:
    chimera_plugin.register()
    results = []
    for fold in range(5):
        define_seed(5)
        path = CONFIGS / f"av__m2__l1__fold{fold}.yaml"
        original = ROOT / "configs/fusion/av012" / path.name
        cfg = ExperimentConfig.from_yaml(str(path))
        old = yaml.safe_load(original.read_text())
        context = BuildContext(config=cfg, stage="train")
        for section in ("loss", "metrics", "optimizer", "seed", "train"):
            assert cfg.get(section) == old[section], section
        data = build_datamodule(cfg.section("data"), context=context)
        reference = build_datamodule(old["data"], context=context)
        populations = {}
        for name, records in data.views.items():
            fingerprint = cohort_fingerprint(records)
            assert fingerprint == cohort_fingerprint(reference.views[name]), name
            populations[name] = {"samples": len(records), "sha256": fingerprint}
        assert set(data.val_dataloader()) == {"val_care", "val_wsm"}
        assert set(data.test_dataloader()) == {"test_care", "test_wsm"}
        weight_audit = {}
        for task in ("depression", "parkinson"):
            labels = [r["targets"][task] for r in data.views["train"]]
            weight_audit[task] = {
                "observed_train_ratio": labels.count(0.0) / labels.count(1.0),
                "preserved_original_weight": cfg.section("loss")["params"][f"{task}_pos_weight"],
            }
        # Audit all TRAIN/VAL audio logits without reading TEST feature contents.
        logit_digest = hashlib.sha256()
        for name in ("train", "val_care", "val_wsm"):
            for record in data.views[name]:
                artifact = Path(record["artifact_paths"]["audio"])
                logit_digest.update(load_pickle_logits(artifact).tobytes())
        dataset = data.train_dataset
        # Include 16 real records from each corpus in a representative batch.
        indices = []
        for corpus in ("CARE", "WSM"):
            indices.extend([
                i for i, record in enumerate(dataset.records)
                if record["corpus"] == corpus
            ][:16])
        batch = trimodal_collate([dataset[i] for i in indices])
        shapes = {key: list(value.shape) for key, value in batch.inputs.items()}
        assert shapes == {
            "audio": [32, 1, 64],
            "video": [32, 1, 128],
            "audio_logits": [32, 1, 2],
        }
        assert torch.equal(
            batch.masks["observed_targets"], torch.isfinite(batch.targets)
        )
        with patch("torch.load", side_effect=AssertionError("unimodal load forbidden")):
            model = build_model(cfg.section("model"), context=context)
            output = model(batch)
        assert output.preds.shape == (32, 2) and torch.isfinite(output.preds).all()
        assert torch.equal(output.preds, batch.inputs["audio_logits"][:, 0])
        loss_fn = build_loss(cfg.section("loss"), context=context)
        optimizer = build_optimizer(cfg.section("optimizer"), model, context=context)
        assert build_callbacks(cfg.get("callbacks"), context=context)
        assert build_metrics(cfg.get("metrics"), context=context)
        loss_fn(output, batch).backward()
        optimizer.step()
        optimizer.zero_grad()
        loss_fn(model(batch), batch).backward()
        gradients = {}
        for name, parameter in model.named_parameters():
            assert parameter.requires_grad and parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            gradients[name] = float(parameter.grad.abs().sum())
            assert gradients[name] > 0, name
        results.append(
            {
                "fold": fold,
                "config_sha256": sha256(path),
                "populations": populations,
                "input_shapes": shapes,
                "initial_anchor_exact": True,
                "weight_audit": weight_audit,
                "train_val_audio_logits_sha256": logit_digest.hexdigest(),
                "gradient_l1_after_first_update": gradients,
                "trainable_parameters": sum(p.numel() for p in model.parameters()),
            }
        )
        print(
            f"Fold {fold}: cohort, weights, stored logits, shapes and gradients PASS",
            flush=True,
        )
    report = ROOT / "reports/av012_feature_anchor/verification.json"
    atomic_write(
        report, json.dumps({"status": "PASS", "folds": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    verify()
