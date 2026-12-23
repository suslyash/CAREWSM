#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH=src

.venv/bin/python - <<'PY'
from pathlib import Path
import pickle

import yaml


config_dir = Path("configs/fusion")
output_dir = config_dir / "llm_combinations"

output_dir.mkdir(parents=True, exist_ok=True)

baseline = "audio_a2_video_v4_text_t10_audio_anchor"

sources = {
    "a2": "audio_id21",
    "v4": "video_4",
    "t10": "text_id10",
    "g1": "text_llm_gemma31_audio_modernbert_base",
    "g2": "text_llm_gemma31_audio_text_roberta_base",
    "g3": "text_llm_gemma31_audio_video_roberta_base",
    "g4": "text_llm_gemma31_audio_video_text_mpnet",
}

anchor = sources["a2"]

dimensions = {
    "a2": 64,
    "v4": 128,
    "t10": 64,
}

experiments = {}

for g in ("g1", "g2", "g3", "g4"):

    # A2V4: replace audio features
    experiments[f"{g}_v4"] = [g, "v4"]

    # A2V4: replace video features
    experiments[f"a2_{g}"] = ["a2", g]

    # A2V4 + LLM / A2V4T10: replace text features
    experiments[f"a2_v4_{g}"] = ["a2", "v4", g]

    # A2V4T10: replace audio features
    experiments[f"{g}_v4_t10"] = [g, "v4", "t10"]

    # A2V4T10: replace video features
    experiments[f"a2_{g}_t10"] = ["a2", g, "t10"]

    # A2V4T10 + LLM features
    experiments[f"a2_v4_t10_{g}"] = [
        "a2", "v4", "t10", g
    ]

# Replace multiple feature sources
experiments.update({
    "g3": ["g3"],
    "g3_t10": ["g3", "t10"],
    "g4": ["g4"],
})


for fold in range(5):

    base_path = config_dir / f"{baseline}_fold{fold}.yaml"

    with base_path.open() as file:
        base_config = yaml.safe_load(file)

    care_root = Path(base_config["data"]["params"]["care_root"])
    wsm_root = Path(base_config["data"]["params"]["wsm_root"])

    # Determine actual feature dimensions.
    for key in ("g1", "g2", "g3", "g4"):
        source = sources[key]
        filename = f"{source}_fold{fold}.pickle"

        artifact_path = None

        for root in (care_root, wsm_root):
            artifact_path = next(
                (root / "extracted_unimodal").rglob(filename),
                None,
            )

            if artifact_path is not None:
                break

        if artifact_path is None:
            raise FileNotFoundError(filename)

        with artifact_path.open("rb") as file:
            artifact = pickle.load(file)

        features = artifact["shared_features"]

        if features.ndim != 2 or features.shape[0] != 1:
            raise ValueError(
                f"Invalid feature shape in {artifact_path}: "
                f"{features.shape}"
            )

        dimensions[key] = int(features.shape[1])

        print(f"Fold {fold}: {key} dimension = {dimensions[key]}")

    for name, feature_keys in experiments.items():

        with base_path.open() as file:
            config = yaml.safe_load(file)

        feature_sources = [
            sources[key] for key in feature_keys
        ]

        # Load the anchor logits even when anchor features
        # are not included in GRAF.
        modalities = list(
            dict.fromkeys([anchor, *feature_sources])
        )

        config["data"]["params"]["modalities"] = modalities

        config["model"]["params"]["feature_dimensions"] = {
            sources[key]: dimensions[key]
            for key in feature_keys
        }

        config["model"]["params"]["anchor_modality"] = anchor

        experiment_name = f"llm_{name}_audio_anchor"
        run_name = f"{experiment_name}_fold{fold}"

        config["experiment_info"]["params"].update({
            "experiment_name": experiment_name,
            "run_name": run_name,
        })

        target = output_dir / f"{run_name}.yaml"

        with target.open("w") as file:
            yaml.safe_dump(
                config,
                file,
                sort_keys=False,
            )

        print(f"Generated: {target}")


print(f"Generated {len(experiments) * 5} configs")
PY

for config in configs/fusion/llm_combinations/*_fold*.yaml; do
    echo
    echo "=================================================="
    echo "Running: $config"
    echo "=================================================="

    bash scripts/run_experiment.sh "$config"
done

echo "All LLM feature experiments completed."