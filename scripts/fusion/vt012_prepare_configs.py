"""Prepare the fixed VT012 Validation-only configuration matrix."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "configs/fusion/vt012"
VARIANTS = {
    "VT1": ("text_id9", "video"),
    "VT2": ("text_id10", "video"),
    "VT3": ("text_id9", "text"),
    "VT4": ("text_id10", "text"),
    "VT5": ("text_id9", "audio"),
    "VT6": ("text_id10", "audio"),
}


def build_config(variant: str, fold: int) -> dict:
    text_source, anchor = VARIANTS[variant]
    weights = yaml.safe_load(
        (
            ROOT
            / f"configs/fusion/at012_control/at1__fold{fold}.yaml"
        ).read_text()
    )["loss"]["params"]
    run_name = f"{variant.lower()}__fold{fold}"
    return {
        "data": {
            "name": "carewsm_fusion",
            "params": {
                "care_root": "/media/maxim/Databases/CARE",
                "wsm_root": "/media/maxim/Databases/WSM_NEW",
                "manifest": "reports/feature_audit/sample_feature_availability.csv",
                "validity_manifest": "logs/fusion/advanced/audit/availability.csv",
                "fold": fold,
                "modalities": ["video", "text"],
                "audio_source": "audio_id2",
                "video_source": "video_4",
                "text_source": text_source,
                "representation_key": "shared_features",
                "common_cohort": True,
                "strict_test_split": True,
                "extra_logit_modalities": [anchor],
                "batch_size": 32,
                "num_workers": 8,
                "shuffle_train": True,
            },
        },
        "model": {
            "name": "carewsm_vt012_feature_anchored_m2",
            "params": {"anchor": anchor},
        },
        "loss": {
            "name": "carewsm_weighted_depression_parkinson_bce",
            "params": weights,
        },
        "metrics": [{"name": "carewsm_masked_multitask_classification"}],
        "optimizer": {
            "name": "adamw_optimizer",
            "params": {"lr": 0.0001, "weight_decay": 0.0},
        },
        "seed": 5,
        "train": {
            "params": {
                "collect_cache": True,
                "device": "cuda",
                "epochs": 50,
                "grad_clip_norm": 1.0,
                "log_every_steps": 100,
                "mixed_precision": True,
            }
        },
        "experiment_info": {
            "params": {
                "experiment_name": "fusion/vt012",
                "run_name": run_name,
                "include_time": False,
            }
        },
        "callbacks": [
            {"name": "carewsm_validation_monitor", "params": {}},
            {
                "name": "av016_epoch0_callback",
                "params": {
                    "log_path": "logs",
                    "experiment_name": "fusion/vt012",
                    "run_name": run_name,
                },
            },
            {
                "name": "checkpoint_callback",
                "params": {
                    "filename_template": "epoch={epoch}_{monitor}={value:.4f}.pt",
                    "log_path": "logs",
                    "experiment_name": "fusion/vt012",
                    "run_name": run_name,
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
            {
                "name": "carewsm_summary_callback",
                "params": {"filename": "summary.txt"},
            },
        ],
        "logging": [
            {
                "name": "console_file_logger",
                "params": {
                    "console_level": "INFO",
                    "file_level": "INFO",
                    "log_file": "train.log",
                    "log_path": "logs",
                    "experiment_name": "fusion/vt012",
                    "run_name": run_name,
                },
            }
        ],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS:
        for fold in range(5):
            path = OUT / f"{variant.lower()}__fold{fold}.yaml"
            path.write_text(
                yaml.safe_dump(build_config(variant, fold), sort_keys=False)
            )


if __name__ == "__main__":
    main()
