#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$root"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
for variant in spherical_mean geometric_median trimmed_mean_010 huber_05 huber_10 huber_15 spherical_huber_10; do
    for architecture in independent cross_task; do
        experiment="llm_a2_g2_v4_robust_${variant}_${architecture}"
        for fold in 0 1 2 3 4; do
            config="configs/fusion/robust_prototype_residual/${experiment}_fold${fold}.yaml"
            printf 'Running %s, fold %s\n' "$experiment" "$fold"
            bash "$root/scripts/run_experiment.sh" "$config"
        done
    done
done
