#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=src

tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT

models=(
    audio_a2_video_v4_audio_anchor
    audio_a2_video_v4_text_t10_audio_anchor
)

for model in "${models[@]}"; do
    for fold in {0..4}; do

        source="configs/fusion/${model}_fold${fold}.yaml"
        target="$tmp_dir/${model}_fold${fold}.yaml"

        .venv/bin/python - "$source" "$target" <<'PY'
import sys
import yaml

source, target = sys.argv[1:]

with open(source) as file:
    config = yaml.safe_load(file)

params = config["experiment_info"]["params"]
params["experiment_name"] += "_regularization"

with open(target, "w") as file:
    yaml.safe_dump(config, file, sort_keys=False)
PY

        .venv/bin/chimera-ml sweep \
            -b "$target" \
            -s configs/fusion/sweeps/regularization.yaml \
            --sweep-name "regularization_fold${fold}"

    done
done