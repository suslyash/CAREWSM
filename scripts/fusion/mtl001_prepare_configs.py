"""Freeze the 120 MTL001 configurations."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "configs/fusion/mtl001"
METHODS = {
    "S1": "equal",
    "S2": "stch",
    "S3": "progress",
    "S4": "ra_stch",
    "S5": "gradnorm",
    "S6": "pcgrad",
    "S7": "cagrad",
    "S8": "dbmtl",
}
ARCHITECTURES = {
    "M1": {
        "modalities": ["audio", "video"],
        "text_source": "text_id10",
        "model": "carewsm_feature_anchored_m2",
        "model_params": {},
    },
    "M2": {
        "modalities": ["audio", "video", "text"],
        "text_source": "text_id10",
        "model": "carewsm_trimodal_feature_anchored_m2",
        "model_params": {},
    },
    "M3": {
        "modalities": ["video", "text"],
        "text_source": "text_id9",
        "model": "carewsm_vt012_feature_anchored_m2",
        "model_params": {"anchor": "audio"},
    },
}


def weights(fold: int) -> dict[str, float]:
    path = ROOT / f"configs/fusion/at012_control/at1__fold{fold}.yaml"
    return yaml.safe_load(path.read_text())["loss"]["params"]


def build_config(architecture: str, strategy: str, fold: int) -> dict:
    spec = ARCHITECTURES[architecture]
    run_name = f"{architecture.lower()}__{strategy.lower()}__fold{fold}"
    return {
        "data": {
            "name": "carewsm_fusion",
            "params": {
                "care_root": "/media/maxim/Databases/CARE",
                "wsm_root": "/media/maxim/Databases/WSM_NEW",
                "manifest": "reports/feature_audit/sample_feature_availability.csv",
                "validity_manifest": "logs/fusion/advanced/audit/availability.csv",
                "fold": fold,
                "modalities": spec["modalities"],
                "audio_source": "audio_id2",
                "video_source": "video_4",
                "text_source": spec["text_source"],
                "representation_key": "shared_features",
                "common_cohort": True,
                "strict_test_split": True,
                "extra_logit_modalities": ["audio"],
                "batch_size": 32,
                "num_workers": 8,
                "shuffle_train": True,
            },
        },
        "model": {"name": spec["model"], "params": spec["model_params"]},
        "loss": {
            "name": "carewsm_mtl001",
            "params": {
                "method": METHODS[strategy],
                "depression_pos_weight": weights(fold)["depression_pos_weight"],
                "parkinson_pos_weight": weights(fold)["parkinson_pos_weight"],
                "tau": 0.1,
                "progress_temperature": 0.25,
                "progress_reference_depression": 0.5,
                "progress_reference_parkinson": 0.5,
                "controller_ema": 0.8,
                "grad_ema": 0.9,
                "weight_min": 0.2,
                "weight_max": 0.8,
                "pcgrad_seed": 5,
                "calpha": 0.5,
                "gradnorm_alpha": 1.5,
                "gradnorm_weight_lr": 0.025,
                "db_beta": 0.9,
                "db_beta_sigma": 0.0,
            },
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
                "experiment_name": "fusion/mtl001",
                "run_name": run_name,
                "include_time": False,
            }
        },
        "callbacks": [
            {"name": "carewsm_validation_monitor", "params": {}},
            {
                "name": "carewsm_stageg_mtl_callback",
                "params": {},
            },
            {
                "name": "av016_epoch0_callback",
                "params": {
                    "log_path": "logs",
                    "experiment_name": "fusion/mtl001",
                    "run_name": run_name,
                },
            },
            {
                "name": "checkpoint_callback",
                "params": {
                    "filename_template": "epoch={epoch}_{monitor}={value:.4f}.pt",
                    "log_path": "logs",
                    "experiment_name": "fusion/mtl001",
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
            {"name": "carewsm_summary_callback", "params": {"filename": "summary.txt"}},
        ],
        "logging": [
            {
                "name": "console_file_logger",
                "params": {
                    "console_level": "INFO",
                    "file_level": "INFO",
                    "log_file": "train.log",
                    "log_path": "logs",
                    "experiment_name": "fusion/mtl001",
                    "run_name": run_name,
                },
            }
        ],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for architecture in ARCHITECTURES:
        for strategy in METHODS:
            for fold in range(5):
                path = OUT / f"{architecture.lower()}__{strategy.lower()}__fold{fold}.yaml"
                path.write_text(yaml.safe_dump(build_config(architecture, strategy, fold), sort_keys=False))


if __name__ == "__main__":
    main()
