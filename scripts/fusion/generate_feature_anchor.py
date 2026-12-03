"""Derive exactly five stored-audio-anchor configs from the original AV M2/L1."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/fusion/av012_feature_anchor"
SERIES = "fusion/av012_feature_anchor"


def generate() -> None:
    CONFIGS.mkdir(parents=True, exist_ok=True)
    for fold in range(5):
        name = f"av__m2__l1__fold{fold}"
        source = ROOT / "configs/fusion/av012" / f"{name}.yaml"
        config = yaml.safe_load(source.read_text())
        data = config["data"]["params"]
        data.pop("extra_representation_keys")  # M2 never used these video arrays.
        data["extra_logit_modalities"] = ["audio"]
        config["model"] = {"name": "carewsm_feature_anchored_m2", "params": {}}
        config["experiment_info"]["params"]["experiment_name"] = SERIES
        for callback in config["callbacks"]:
            if callback["name"] == "checkpoint_callback":
                callback["params"]["experiment_name"] = SERIES
        config["callbacks"].append(
            {
                "name": "snapshot_callback",
                "params": {"log_path": "logs", "include": ["src"]},
            }
        )
        config["logging"] = [
            {
                "name": "console_file_logger",
                "params": {
                    "log_path": "logs",
                    "console_level": "INFO",
                    "file_level": "INFO",
                },
            },
            {
                "name": "mlflow_logger",
                "params": {"tracking_uri": f"sqlite:///logs/{SERIES}/mlflow.db"},
            },
        ]
        (CONFIGS / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Generated five configs in {CONFIGS}")


if __name__ == "__main__":
    generate()
