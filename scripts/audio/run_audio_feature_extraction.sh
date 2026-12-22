#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

cd -- "$root"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"

shopt -s nullglob

experiments=(
    "deep_gated interp_B_mean_gated64_equal"
    "deep_phonological_gated interp_BP_mean_gated64_equal"
    "deep_egemaps_phonological_articulatory_gated interp_BEPA_mean_gated64_equal"
)

for experiment in "${experiments[@]}"; do
    read -r config_name run_name <<< "$experiment"

    for fold in 0 1 2 3 4; do
        config="configs/audio_feature_extraction/${config_name}_fold${fold}.yaml"

        checkpoints=(
            logs_old/audio/"${run_name}_fold${fold}_"*/checkpoints/epoch=*.pt
        )

        if [[ ${#checkpoints[@]} -ne 1 ]]; then
            echo "Expected exactly one checkpoint for ${run_name}_fold${fold}" >&2
            exit 1
        fi

        echo "Extracting features: ${config_name}_fold${fold}"
        echo "Checkpoint: ${checkpoints[0]}"

        "$root/.venv/bin/chimera-ml" eval \
            -c "$config" \
            --checkpoint-path "${checkpoints[0]}" \
            --with-features
    done
done