"""Generate and run the fixed AV-013 six-configuration matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/fusion/av013"
WEIGHTS = (
    (1.759119861030689, 2.358878504672897),
    (1.747422680412371, 2.375234521575985),
    (1.748143917761279, 2.3653308480894686),
    (1.739749430523918, 2.4134980988593155),
    (1.740846681922197, 2.3594771241830066),
)
MODELS = {
    "h1": "carewsm_hierarchical_text_residual",
    "h2": "carewsm_trimodal_feature_anchored_m2",
    "h3": "carewsm_reliability_text_residual",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config(model: str, loss: str, fold: int, run_name: str) -> dict:
    source = yaml.safe_load(
        (
            ROOT
            / "configs/fusion/av012_feature_anchor"
            / f"av__m2__l1__fold{fold}.yaml"
        ).read_text()
    )
    depression, parkinson = WEIGHTS[fold]
    if loss == "l2":
        depression, parkinson = depression**0.5, parkinson**0.5
    source["data"]["params"].update(
        {
            "fold": fold,
            "modalities": ["audio", "video", "text"],
            "extra_logit_modalities": ["audio", "video", "text"],
        }
    )
    source["model"] = {"name": MODELS[model], "params": {}}
    source["loss"]["params"] = {
        "depression_pos_weight": depression,
        "parkinson_pos_weight": parkinson,
    }
    source["experiment_info"]["params"].update(
        {"experiment_name": "fusion/av013", "run_name": run_name}
    )
    for callback in source["callbacks"]:
        if callback["name"] == "checkpoint_callback":
            callback["params"].update(
                {"experiment_name": "fusion/av013", "run_name": run_name}
            )
    source["logging"][1]["params"][
        "tracking_uri"
    ] = "sqlite:///logs/fusion/av013/mlflow.db"
    return source


def generate() -> None:
    CONFIGS.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in ("h1", "h2", "h3"):
        for loss in ("l1", "l2"):
            for fold in range(5):
                name = f"avt__{model}__{loss}__fold{fold}"
                path = CONFIGS / f"{name}.yaml"
                path.write_text(
                    yaml.safe_dump(config(model, loss, fold, name), sort_keys=False)
                )
                rows.append(
                    {
                        "run_name": name,
                        "model": model,
                        "loss": loss,
                        "fold": fold,
                        "config_sha256": sha256(path),
                    }
                )
    with (CONFIGS / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated {len(rows)} AV-013 configs")


def run() -> None:
    for path in sorted(CONFIGS.glob("avt__*.yaml")):
        subprocess.run(
            [str(ROOT / ".venv/bin/chimera-ml"), "train", "-c", str(path)],
            cwd=ROOT,
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("generate", "run"))
    args = parser.parse_args()
    (generate if args.action == "generate" else run)()


if __name__ == "__main__":
    main()
