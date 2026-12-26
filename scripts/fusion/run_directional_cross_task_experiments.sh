#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$root"

variants=(
    pd_to_depression
    depression_to_pd
    cross_task_reg0001
    cross_task_reg001
    cross_task_reg01
    confidence_gated_cross_task
)

for variant in "${variants[@]}"; do
    experiment="llm_a2_g2_v4_${variant}_prototype_residual"
    for fold in 0 1 2 3 4; do
        config="configs/fusion/directional_cross_task_prototypes/${experiment}_fold${fold}.yaml"
        printf 'Running %s, fold %s\n' "$experiment" "$fold"
        bash "$root/scripts/run_experiment.sh" "$config"
    done
done
