#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$root"

combinations=(
    llm_a2_v4_t10_g1_audio_anchor
    llm_g2_v4_audio_anchor
)
variants=(
    corpus_bias
    audio_global_prototype_residual
    audio_corpus_prototype_residual
    multimodal_global_prototype_residual
    multimodal_corpus_prototype_residual
    corpus_specific_prototype_augmented_graf
)

for combination in "${combinations[@]}"; do
    for variant in "${variants[@]}"; do
        experiment="${combination}_${variant}"
        for fold in 0 1 2 3 4; do
            config="configs/fusion/prototype_residual/${experiment}_fold${fold}.yaml"
            printf 'Running %s, fold %s\n' "$experiment" "$fold"
            bash "$root/scripts/run_experiment.sh" "$config"
        done
    done
done
