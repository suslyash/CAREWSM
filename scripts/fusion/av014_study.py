"""Generate and manage the prespecified AV-014/F7 fusion study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/fusion/av014"
RUNTIME = ROOT / "logs/fusion/av014"
REPORT = ROOT / "reports/av014"
WEIGHTS = (
    (1.759119861030689, 2.358878504672897),
    (1.747422680412371, 2.375234521575985),
    (1.748143917761279, 2.3653308480894686),
    (1.739749430523918, 2.4134980988593155),
    (1.740846681922197, 2.3594771241830066),
)
MATRIX = {
    "F1": ("AV", "audio_id2", "video_4", None, True, True),
    "F2": ("AT", "audio_id2", None, "text_id9", True, True),
    "F3": ("AT", "audio_id2", None, "text_id10", True, True),
    "F4": ("AVT", "audio_id2", "video_4", "text_id9", True, True),
    "F5": ("AVT", "audio_id2", "video_4", "text_id10", True, True),
    "F6": ("AVT", "audio_id2", "video_4", "text_id10", True, False),
    "F7": ("AVT", "audio_id2", "video_4", "text_id10", False, True),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_config(name: str, fold: int) -> dict[str, Any]:
    kind, audio, video, text, shared, anchor = MATRIX[name]
    modalities = ["audio"] + (["video"] if video else []) + (["text"] if text else [])
    sources = {"audio": audio}
    if video:
        sources["video"] = video
    if text:
        sources["text"] = text
    params = {
        "care_root": "/media/maxim/Databases/CARE",
        "wsm_root": "/media/maxim/Databases/WSM_NEW",
        "manifest": "reports/feature_audit/sample_feature_availability.csv",
        "validity_manifest": "logs/fusion/advanced/audit/availability.csv",
        "fold": fold,
        "modalities": modalities,
        "audio_source": audio,
        "video_source": video or "video_4",
        "text_source": text or "text_id10",
        "representation_keys": {
            modality: [
                *(["shared_features"] if shared else []),
                "depression_features",
                "pd_features",
            ]
            for modality in modalities
        },
        "extra_logit_modalities": modalities,
        "common_cohort": True,
        "strict_test_split": True,
        "batch_size": 32,
        "num_workers": 8,
        "shuffle_train": True,
    }
    run = f"{name.lower()}__fold{fold}"
    return {
        "data": {"name": "carewsm_fusion", "params": params},
        "model": {
            "name": "carewsm_disease_specific_audio_anchored_fusion",
            "params": {
                "modalities": modalities,
                "dimensions": {"audio": 64, "video": 128, "text": 64},
                "use_shared_features": shared,
                "audio_anchor": anchor,
                "reliability_gate": True,
                "hidden_dim": 64,
                "attention_heads": 4,
                "dropout": 0.1,
            },
        },
        "loss": {
            "name": "carewsm_weighted_depression_parkinson_bce",
            "params": {
                "depression_pos_weight": WEIGHTS[fold][0],
                "parkinson_pos_weight": WEIGHTS[fold][1],
            },
        },
        "metrics": [{"name": "carewsm_masked_multitask_classification"}],
        "optimizer": {
            "name": "adamw_optimizer",
            "params": {"lr": 1e-4, "weight_decay": 0.0},
        },
        "seed": 5,
        "train": {
            "params": {
                "device": "cuda",
                "epochs": 50,
                "grad_clip_norm": 1.0,
                "mixed_precision": True,
            }
        },
        "experiment_info": {
            "params": {
                "experiment_name": "fusion/av014",
                "run_name": run,
                "include_time": False,
            }
        },
        "callbacks": [
            {"name": "carewsm_validation_monitor", "params": {}},
            {
                "name": "checkpoint_callback",
                "params": {
                    "filename_template": "epoch={epoch}_{monitor}={value:.4f}.pt",
                    "log_path": "logs",
                    "experiment_name": "fusion/av014",
                    "run_name": run,
                    "mode": "max",
                    "monitor": "val_mean_corpora_tasks/macro_recall",
                    "save_last": True,
                    "save_top_k": 1,
                },
            },
            {
                "name": "early_stopping_callback",
                "params": {
                    "min_delta": 0.0,
                    "mode": "max",
                    "monitor": "val_mean_corpora_tasks/macro_recall",
                    "patience": 7,
                },
            },
            {"name": "carewsm_summary_callback", "params": {"filename": "summary.txt"}},
        ],
        "logging": [],
    }


def generate() -> None:
    CONFIGS.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in MATRIX:
        for fold in range(5):
            path = CONFIGS / f"{name.lower()}__fold{fold}.yaml"
            path.write_text(yaml.safe_dump(make_config(name, fold), sort_keys=False))
            rows.append(
                {
                    "configuration": name,
                    "fold": fold,
                    "config": str(path.relative_to(ROOT)),
                    "config_sha256": sha256(path),
                }
            )
    with (CONFIGS / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated {len(rows)} AV-014 configurations")


def run() -> None:
    manifest = list(csv.DictReader((CONFIGS / "manifest.csv").open()))
    for row in manifest:
        config = ROOT / row["config"]
        subprocess.run(
            [str(ROOT / ".venv/bin/chimera-ml"), "train", "-c", str(config)], check=True
        )


def validate_configs() -> None:
    from chimera_ml.core.config import ExperimentConfig

    paths = sorted(CONFIGS.glob("*.yaml"))
    for path in paths:
        ExperimentConfig.from_yaml(str(path))
    print(f"Validated {len(paths)} AV-014 configurations")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("generate", "run", "validate-configs"))
    args = parser.parse_args()
    {"generate": generate, "run": run, "validate-configs": validate_configs}[
        args.action
    ]()


if __name__ == "__main__":
    main()
