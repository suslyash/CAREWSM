#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

experiments=(
    audio_a2_video_v4_audio_anchor
    audio_a2_text_t9_audio_anchor
    video_v4_text_t9_video_anchor
    audio_a2_video_v4_text_t10_audio_anchor
    video_v4_text_t9_audio_a2_anchor
    video_v4_text_t10_audio_a2_anchor
)

for experiment in "${experiments[@]}"; do
    echo "Running experiment: $experiment"

    bash "$root/scripts/run_cross_validation.sh" \
        "$root/configs/fusion/$experiment"
done