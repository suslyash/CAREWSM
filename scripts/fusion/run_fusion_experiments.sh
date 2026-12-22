#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

cd -- "$root"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"

experiments=(
    audio_a2_video_v4_audio_anchor
    audio_a2_text_t9_audio_anchor
    video_v4_text_t9_video_anchor
    audio_a2_video_v4_text_t10_audio_anchor
    video_v4_text_t9_audio_a2_anchor
    video_v4_text_t10_audio_a2_anchor
)

for experiment in "${experiments[@]}"; do
    for fold in 0 1 2 3 4; do
        config="configs/fusion/${experiment}_fold${fold}.yaml"

        echo "Running experiment: $experiment, fold: $fold"

        "$root/.venv/bin/chimera-ml" train -c "$config"
    done
done