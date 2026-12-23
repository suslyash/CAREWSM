#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH=src

tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT

models=(
    llm_a2_v4_t10_g1_audio_anchor
    llm_g4_audio_anchor
    llm_g2_v4_audio_anchor
    llm_g4_v4_t10_audio_anchor
    llm_g2_v4_t10_audio_anchor
)

for model in "${models[@]}"; do
    for fold in {0..4}; do

        source="configs/fusion/llm_combinations/${model}_fold${fold}.yaml"
        target="$tmp_dir/${model}_fold${fold}.yaml"

        .venv/bin/python - "$source" "$target" <<'PY'
import sys
import yaml

source, target = sys.argv[1:]

with open(source) as file:
    config = yaml.safe_load(file)

config["experiment_info"]["params"]["experiment_name"] += "_combined"

with open(target, "w") as file:
    yaml.safe_dump(
        config,
        file,
        sort_keys=False,
    )
PY

        echo
        echo "=================================================="
        echo "Running: $model, fold $fold"
        echo "=================================================="

        .venv/bin/chimera-ml sweep \
            -b "$target" \
            -s configs/fusion/sweeps/llm_combined.yaml \
            --sweep-name "combined_fold${fold}"

    done
done

echo "All LLM combined experiments completed."