#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$root"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
for variant in fixed_lambda025 fixed_lambda050 fixed_lambda075 adaptive_tau20 adaptive_tau50 global_only; do
    for architecture in independent cross_task; do
        experiment="llm_a2_g2_v4_shrinkage_${variant}_${architecture}"
        for fold in 0 1 2 3 4; do
            config="configs/fusion/shrinkage_prototype_residual/${experiment}_fold${fold}.yaml"
            printf 'Running %s, fold %s\n' "$experiment" "$fold"
            bash "$root/scripts/run_experiment.sh" "$config"
        done
    done
done
