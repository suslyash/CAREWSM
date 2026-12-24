#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$root"

combinations=(
    llm_a2_v4_t10_g1_audio_anchor
    llm_g2_v4_audio_anchor
)
architectures=(
    graf
    multimodal_corpus_prototype_residual
)

for combination in "${combinations[@]}"; do
    for architecture in "${architectures[@]}"; do
        for weighting in record participant; do
            experiment="${combination}_${architecture}_participant_balanced_mtl_class_weighting_${weighting}"
            for fold in 0 1 2 3 4; do
                config="configs/fusion/participant_balanced_mtl/${experiment}_fold${fold}.yaml"
                printf 'Running %s, fold %s\n' "$experiment" "$fold"
                bash "$root/scripts/run_experiment.sh" "$config"
            done
        done
    done
done
