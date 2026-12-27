#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$root"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"

baseline=llm_a2_g2_v4_shrinkage_fixed_lambda075_cross_task
shopt -s nullglob

for fold in 0 1 2 3 4; do
    checkpoints=(
        logs/fusion/"$baseline"/"${baseline}_fold${fold}_"*/checkpoints/epoch=*_val_mean_macro_recall=*.pt
    )
    if [[ ${#checkpoints[@]} -ne 1 ]]; then
        echo "Expected one original best checkpoint for fold $fold, found ${#checkpoints[@]}" >&2
        exit 1
    fi

    for modalities in a2_g2_v4 a2_g2 a2_v4 a2 g2_v4 g2 v4; do
        name="missing_modality_${modalities}_fold${fold}"
        run_dir="logs/fusion/$name/$name"
        mkdir -p -- "$run_dir"
        "$root/.venv/bin/chimera-ml" eval \
            -c "configs/fusion/missing_modality/$name.yaml" \
            --checkpoint-path "${checkpoints[0]}" 2>&1 | tee "$run_dir/eval.log"
    done
done
